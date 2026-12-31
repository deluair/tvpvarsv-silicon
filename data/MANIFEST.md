# Empirical inputs

Verified 2026-12-30 against the staged extracts. Row counts exclude headers. Column counts include dates.

| File | Rows | Columns | First through last observation | SHA-256 of committed bytes |
|---|---:|---:|---|---|
| fred_kpsw1991.csv | 319 | 7 | 1947-01-01 through 2026-07-01 | `c8672e4f09dff6d7cad5963dc7555976bb3a153e77da2563168f58dfe38b9339` |
| ff49_daily_2000_2026.csv.gz | 6748 | 50 | 2000-01-03 through 2026-10-30 | `4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33` |

## Quarterly US national accounts

VERIFIED against the US Bureau of Economic Analysis series distributed by FRED, updated 2026-12-23. [Real GDP](https://fred.stlouisfed.org/series/GDPC1), [real personal consumption expenditures](https://fred.stlouisfed.org/series/PCECC96) and [real gross private domestic investment](https://fred.stlouisfed.org/series/GPDIC1) end at 24,663.360, 16,951.845 and 4,858.488 billion chained 2017 dollars, seasonally adjusted annual rates. The staged filename refers to the series selection. These are revised data through 2026 Q3. The precise original download timestamp was not recorded.

Copied unchanged from `/tmp/sota-data/fred_kpsw1991.csv`. Checked quarter continuity and recomputed the natural logs log_y, log_c and log_i from every level. Benchmark growth is 100 times the first difference of natural logs, in log percentage points per quarter.

## Daily US industry returns

VERIFIED against the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [49 Industry Portfolios daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip), CRSP 202610 vintage. Archive SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`. Compared the first (value-weighted) panel divided by 100 to every staged decimal return at eight decimal places. No missing codes in this window. The benchmark multiplies returns by 100 before smoothing each industry separately.

Compressed `/tmp/sota-data/ff49_daily_2000_2026.csv` with `gzip -cn`. Decompressed SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`. Data remain subject to their respective source terms.
