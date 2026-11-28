# Factor neutralization reconciliation (SPEC-0007)

This is the reconciliation baseline that SPEC-0007's `reconciliation` field points at. Rerun it and add a
section whenever the design matrix, the missing-value semantics or the retention definitions change. Script:
`scripts/reconcile_factor_neutralization.py`.

## 2026-10-22: CSI300, 2022–2025, one LightGBM signal

**Inputs**

- Signal: test predictions of one LightGBM model on CSI300, 289,760 rows, 966 trading days, 405 instruments,
  2022-01-04 to 2025-12-26.
- Exposures: point-in-time Shenwan level-1 industry and free-float market cap, built by
  `scripts/build_neutralization_exposure_panel.py`.
- Labels: `label_1d` of the matching execution panel.
- Design: intercept + K−1 Shenwan level-1 dummies + zscore(log free-float cap); `min_observations=30`,
  `min_residual_dof=10`.

**Residuals, point by point**

| Comparison | Common keys | NaN mismatches | Max abs diff | Diffs > 1e-10 |
|---|---|---|---|---|
| Kernel long format vs independent OLS (normal equations + pseudo-inverse; design A: intercept + K−1 dummies + z(log cap)) | 289,361 | 0 | 5.2e-15 | 0 |
| Kernel long format vs independent OLS (design B: one dummy per industry, no intercept, raw log cap) | 289,361 | 0 | 4.0e-14 | 0 |
| Kernel long format vs kernel wide format `neutralize_factor_matrix` | 289,361 | 0 | 0 | 0 |
| Kernel long format (industry only) vs an independently written `lstsq` | 289,623 | 0 | 1.7e-15 | 0 |

399 rows are set to NaN because the exposure panel lacks their industry or market cap (`missing_exposure`); no
date ran short of residual degrees of freedom. The largest normalized inner product of residuals with a design
column is 1.2e-14; the mean R² of residuals on the exposures is 2e-29.

**IC (common finite sample, 962 days)**

| | Kernel `evaluate_neutralization` | Independent daily `scipy.stats` | Diff |
|---|---|---|---|
| raw IC | 0.017214 | 0.017214 | 0 |
| neutralized IC | 0.007489 | 0.007489 | 1.7e-18 |
| raw RankIC | 0.043015 | 0.043015 | 0 |
| neutralized RankIC | 0.025563 | 0.025563 | 0 |
| IC retention | 0.4351 | 0.4351 | — |
| RankIC retention | 0.5943 | 0.5943 | — |

Industry and log market cap explain 0.296 of the raw signal's variance (mean daily R²).

**Wide-format throughput** (300 synthetic factor columns on the same exposure panel, including columns with 2%
random missing values)

| | Time | Note |
|---|---|---|
| `neutralize_factor_matrix`, 300 columns | 37 s | max diff 7.1e-14 against the long format on the first 20 columns |
| `neutralize_factor_panel` column by column (extrapolated from 20 columns) | 1369 s | about 37× |
| `evaluate_neutralization_matrix`, 300 columns | 95 s | four daily correlations per column; can be vectorized later |

## Evaluation stage end to end

Same signal; `portfolio_v1` with `qlib_daily` accounting, Top50 Drop5, open execution, buy 5 / sell 15 bp. The
middle column restricts the raw signal to the keys that survive neutralization (dropping the 168 rows without
exposures), so the raw and neutralized columns cover exactly the same instruments.

| 2022-01-04 to 2025-12-26, test | Raw (all rows) | Raw (common sample) | Industry + log cap neutralized |
|---|---|---|---|
| Rows | 281,649 | 281,481 | 281,481 |
| IC mean / t | 0.0172 | 0.0172 / 3.16 | 0.0076 / 2.62 (retention 0.439) |
| RankIC mean / t | 0.0430 | 0.0430 / 7.83 | 0.0257 / 9.96 (retention 0.597) |
| Top50 annualized excess return (net, benchmark SH000300) | +8.9% | **+8.7%** | **+1.1%** |
| Excess IR | 1.23 | 1.21 | 0.20 |
| Top50 max drawdown | −24.7% | −24.7% | −29.4% |
| Mean daily turnover | 0.201 | 0.201 | 0.200 |
| Top50 Shenwan level-1 active share | — | 0.368 | 0.237 |

The common-sample IC and t come from the neutralized run's common-sample daily series, the same convention as
`scripts/reconcile_factor_neutralization.py`.

**Random-basket baseline** (each day, draw 50 instruments without replacement from that day's actual industry
composition; 200 draws, fixed seed): mean 0.250, 5% / 95% quantiles 0.248 / 0.252. The neutralized 0.237 is below
all 200 draws. A first version used a normal approximation to the multinomial and got 0.271; it missed the
finite-population correction and was about 8% too high.

**Exposure slice digest**: `sha256:f9af9c4ee54f96b23079d67820352f3f547b2de3f1151ba7c5b2396b1403dd30`, 281,649 rows
(scheme `neutralization-exposure-slice/v1`).

Reading: 30% of the signal's variance is industry and size. With them removed, mean RankIC keeps six tenths, but
its daily volatility falls further, so t rises from 7.8 to 10.0; on the same instruments, net excess return falls
from +8.7% to +1.1%, and the Top50 industry active share drops below the whole random-basket distribution. Most of
the ranking ability survives; most of the money came from industry allocation.
