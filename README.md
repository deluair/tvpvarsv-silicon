# tvpvarsv-silicon

Fit a time-varying parameter VAR with stochastic volatility, inspect impulse responses at different dates and decompose forecast error variance. Python emits a signed ARM64 Mach-O executable on Apple Silicon. The portable backend uses NumPy and SciPy.

## US output, consumption and investment

[BEA data via FRED](data/MANIFEST.md) cover 319 consecutive quarters from 1947 Q1 through 2026 Q3. The table uses all 318 quarter-to-quarter changes, computed as `100 * diff(log(level))`. Units are log percentage points per quarter. Investment growth had the largest sample standard deviation.

| Real series | Mean | Sample SD | Minimum | Maximum |
|---|---:|---:|---:|---:|
| GDP | 0.763 | 1.102 | -8.204 | 7.476 |
| Personal consumption expenditures | 0.795 | 1.067 | -9.051 | 8.522 |
| Gross private domestic investment | 0.963 | 4.776 | -17.564 | 21.302 |

The following estimates come from a separate Horseshoe VAR(1) fit to those growth rates in their original units. The recursive order is GDP, consumption, investment. The first column of estimates is the median contemporaneous GDP response to a one-standard-deviation GDP shock. The remaining columns show posterior mean shares of investment forecast error variance, cumulating responses from impact through lag eight, inclusive.

| Quarter | GDP impact (log pp) | GDP shock | Consumption shock | Investment shock |
|---|---:|---:|---:|---:|
| 1947 Q3 | 0.910 | 39.24% | 19.78% | 40.99% |
| 1987 Q1 | 0.397 | 22.05% | 54.05% | 23.90% |
| 2026 Q3 | 0.377 | 14.54% | 14.06% | 71.40% |

Shares may differ from 100% in total due to rounding. The own-shock share was highest at the last of these three dates. This decomposition depends on ordering and the assumption that date-specific parameters stay fixed over the response horizon. The fit uses seed 42, 1,000 burn-in sweeps and 2,000 retained draws. The log-likelihood chain has an estimated effective sample size of 48.8 and a Monte Carlo standard error of 3.23 for its mean. Treat these as reproducibility results from one chain. They do not establish convergence or identify a causal policy effect.

## Run locally

From the repository root with Python 3.10 or later, install the package and local verification dependencies.

```bash
uv venv --python 3.12
uv pip install -e . pytest
.venv/bin/tvpvarsv fit --input data/fred_kpsw1991.csv \
  --columns GDPC1 PCECC96 GPDIC1 --transform log-growth \
  --lags 1 --shrinkage horseshoe --burn 1000 --draws 2000 --json
.venv/bin/tvpvarsv compare --input data/fred_kpsw1991.csv \
  --columns GDPC1 PCECC96 GPDIC1 --transform log-growth --lags 1
```

Both commands accept CSV, JSON arrays of records or numeric rows, and gzip-compressed inputs. `--csv` is an alias for `--input`. Use a header with `--columns` to set the structural order. Without a column list, the reader excludes date, quarter, observation_date and time fields. It preserves row order. Check calendar spacing before fitting. By default, blanks, NA, NaN, null and nonfinite inputs block estimation. `--missing interpolate` linearly fills interior gaps by row before transformation. It uses future observations, so avoid it in real-time evaluations. Omitting the input selects the simulation example.

```python
from tvpvarsv_silicon import TVPVARSV, chain_diagnostics, load_panel

growth = load_panel("data/fred_kpsw1991.csv",
                    ["GDPC1", "PCECC96", "GPDIC1"], transform="log-growth")
model = TVPVARSV(lags=1, shrinkage="horseshoe", burn=1000, n_draws=2000,
                 irf_dates=[0, 158, 316], irf_horizon=8, seed=42)
fit = model.fit(growth, compute_ml=False)
print(fit.irf_summary["median"][:, 0, 0, 0])
print(fit.fevd_summary["mean"][:, 8, 2, :])
print(chain_diagnostics(fit.loglik_draws))
```

Use `model.fit_file(path, columns=..., transform=...)` to read and fit in one call. IRF dates are zero-based after differencing and lag removal. Both posterior arrays use axes for date, horizon, response and shock. The corresponding draws have an extra leading draw axis.

## Model and numerical methods

The triangular model is

$$
A_t y_t = c_t + \sum_{\ell=1}^{p} B_{\ell,t} y_{t-\ell}
          + \operatorname{diag}(\exp(h_t/2))\varepsilon_t,
\qquad \varepsilon_t\sim N(0,I).
$$

* The free elements of the unit lower triangular matrix and the lag coefficients follow random walks with diagonal innovation variances. Equation $i$ uses lagged observations and the negated contemporaneous observations of earlier equations. The prior center uses an augmented SVD least-squares solve with ridge penalty 0.01. A proper prior permits collinear regressors but cannot make their individual effects identifiable from data.
* The Chan–Jeliazkov block precision sampler factors $K=LL^T$ and draws $L^{-T}(L^{-1}b+z)$. Cost is $O(Td^3)$ for block width $d$, with $O(Td^2)$ storage. The native fit specializes widths 4, 5 and 6 for a three-variable VAR(1). The standalone sampler supports dense off-diagonal blocks. SciPy uses LAPACK band storage.
* State variances use `ig`, `horseshoe`, `triple_gamma` or `ssvs`. The latter three interweave centered and noncentered draws. Only SSVS gives `gamma_mean` a posterior inclusion interpretation. The SV step samples auxiliary indicators before the tridiagonal volatility draw, using Omori's ten components or the seven-component KSC approximation with a default log-square offset of 0.0001.
* `parameterization="primiceri"` samples joint reduced-form coefficients, contemporaneous loadings and then SV. It uses diagonal inverse-gamma innovations and a fixed least-squares initial coefficient vector. On Apple Silicon only its joint coefficient band draw runs natively. The two parameterizations imply different priors. Neither enforces stationarity. `fit.spectral_radii()` evaluates the companion matrix at posterior mean parameters.
* `compare_models` aligns the effective dates across lag orders and ranks by conditional WAIC. DIC uses the likelihood at posterior mean parameters. For triangular fits, `log_ml` conditions on the mean log-volatility path. `joint_log_ml` also integrates volatility paths and innovation variances by importance sampling. Both use a Kalman likelihood, fitted Student proposals, and prior integration for shared scales or inclusion probabilities. Check `min_weight_ess` and `joint_min_weight_ess` against `n_is` (CLI `--is-draws`, default 64). Low effective sample sizes make rankings unreliable. The estimated prior center, quadrature, SV mixture and numerical bounds on variances limit exact evidence interpretations. Primiceri evidence is unavailable.
* For a separate static OLS comparison, `regression_diagnostic(X, y, method="HAC", bandwidth=4)` returns coefficients, covariance, standard errors and rank. Supply the intercept explicitly. Options include HC0–HC3, CRV1–CRV3 with `clusters`, Bartlett HAC, and circular pairs `bootstrap` with `block_size`, `draws` and `seed`. The comparator rejects unidentified coefficients. Bayesian uncertainty comes from the posterior draws.

## Same-host measurements

Apple M5 Max, macOS 27.3.1, Python 3.12.14, NumPy 2.6.0, SciPy 1.18.1, Apple clang version 21.0.0 with `-O3 -mcpu=native`. The emitted Mach-O is 33,120 bytes.

Each row reports the median of seven runs after one warm-up, in milliseconds. Engine order rotates. Speedup is reference time divided by ARM64 time. Error is the maximum absolute difference from ARM64 over every returned double. [results.json](benchmarks/results.json) records the individual times, unrounded SHA-256 digests for each engine, inputs, versions and errors. Hash equality is checked across repetitions of the same engine. Floating-point arithmetic differs between engines.

| Workload | ARM64 ms | Clang ms | SciPy ms | vs Clang | vs SciPy | Clang error | SciPy error |
|---|---:|---:|---:|---:|---:|---:|---:|
| GDP precision | 8.866 | 9.442 | 202.040 | 1.07× | 22.79× | 4.219e-15 | 5.457e-12 |
| IG, 150 sweeps | 37.571 | 39.506 | 764.372 | 1.05× | 20.34× | 1.705e-12 | 1.819e-12 |
| Horseshoe, 4 sweeps | 3.561 | 3.785 | 22.326 | 1.06× | 6.27× | 5.878e-11 | 2.910e-11 |
| Triple-Gamma, 4 sweeps | 3.507 | 3.553 | 21.670 | 1.01× | 6.18× | 5.116e-12 | 4.093e-12 |
| SSVS, 4 sweeps | 3.796 | 4.123 | 21.904 | 1.09× | 5.77× | 2.387e-12 | 6.025e-12 |
| FF49 Omori, 6 sweeps | 224.281 | 245.115 | 3,019.731 | 1.09× | 13.46× | 1.819e-12 | 3.638e-12 |
| Horseshoe, 150 sweeps | 39.051 | 42.372 | 795.499 | 1.09× | 20.37× | 4.355e-08 | 4.306e-08 |
| Triple-Gamma, 150 sweeps | 39.416 | 42.355 | 792.290 | 1.07× | 20.10× | 1.050e-04 | 1.313e-04 |
| SSVS, 150 sweeps | 40.541 | 43.460 | 794.733 | 1.07× | 19.60× | 9.700e-10 | 1.401e-09 |

For the four-sweep rows, all transitions start from common initial conditions with no burn-in. They exercise the hierarchical updates and IRFs. The longer fits discard 50 sweeps and retain 100. **The three longer hierarchical fits exceed the 1e-10 tolerance.** Small arithmetic differences feed into subsequent shrinkage, state and volatility draws. The short-run agreement does not imply identical posterior paths.

The GDP precision workload draws 256 paths for a four-state regression with observation variance one and innovation variance 0.0025. Macro timings use standardized growth, 317 effective dates and, for fits, three IRF dates through horizon eight. The FF49 workload smooths 49 separate 6,748-day portfolios, 330,652 actual returns in total, with two burn-in and four retained sweeps per series. Returns are converted from decimals to percent. This measures independent univariate smoothers.

Native and Clang timings include identical Python wrappers, process launch, binary I/O and returned arrays. Python runs in process with the same xoshiro256** stream. Data loading, compilation and high-level diagnostics are outside the timer. Startup matters for short runs. The comparison measures the included C and NumPy/SciPy implementations. Rscript was absent from PATH. No R, Stata or MATLAB timings are claimed.

## Verification

```bash
./scripts/verify.sh
```

The complete local gate requires Apple Silicon macOS, Clang, codesign and otool. It checks tracked files, workflow absence, data digests, machine code and tests, then regenerates the benchmark JSON. It enforces 1e-10 on the precision draw, IG fit, three matched four-sweep comparisons and the FF49 workload. It reports extended-chain drift separately. Timing ratios can change with system load. After remeasurement, use the new JSON for current values.

[Data provenance](data/MANIFEST.md) · [Codebase ledger](docs/CODEBASE_LEDGER.md) · [MIT license for code](LICENSE)
