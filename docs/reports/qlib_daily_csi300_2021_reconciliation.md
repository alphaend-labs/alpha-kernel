# qlib_daily CSI300/2021 reconciliation (internal #240)

Status: **PASS** (2026-09-08)

The internal #223 five-day reversal ScoreArtifact was replayed through the unchanged
`scripts/reconcile_daily_backtest_backends.py` runner at both commits. All 13 Parquet tables
matched exactly, including keys, values, null locations, schemas, dtypes, and row order.

## Provenance

Baseline and candidate are commits of the internal repository; the public repository does not contain them.

- Baseline: `2adb09b94a2c34a70fb9404ce27a5adcf013bf3b`
- Candidate: `68745508c2478940f0ca353325c558fb2130295a`
- Runner SHA-256: `9c8149743de9273463f4b0494103c2fdab6095b32d08e70b25cdb7c278a49c0f`
- Provider release: `investment_data_2026-08-26`
- Provider archive SHA-256: `06b945d78c4223e33f63425bc27d8ae956cb13ae4f9576af8fdeb95300f1beda`
- ScoreArtifact SHA-256: `ca08b7a8196f02e9ca02d106d2cf886fdd952bc781d505de972ecdf784340ec6`
- ScoreArtifact: 83,236 rows, 238 signal days, 353 instruments
- Environment: Python 3.11, NumPy 2.4.6, pandas 2.3.3, PyArrow 25.0.1, pyqlib 0.9.7

The ScoreArtifact uses the exact formula recorded in internal #223:

```python
score = -close.groupby("instrument").pct_change(5, fill_method=None)
```

The request is CSI300, 2021-01-01 through 2021-12-31, benchmark `SH000300`, Top50/Drop5,
`risk_degree=0.95`, open execution, 5/15 bps buy/sell cost, CNY 5 minimum cost, CNY 100
million initial account, and 100-share trade units.

## Results

- Baseline filled rows: 2,342
- Candidate filled rows: 2,342
- Tables compared: 13
- Key differences: 0
- Value differences: 0
- NaN differences: 0

The raw 5.2 MB audit bundle is stored outside Git at
`$ALPHA_KERNEL_DATA_ROOT/reconciliation/issue240/qlib_daily_csi300_2021_6874550_v2`.
Its `report.json` contains per-column difference counts and SHA-256 values for each output.
The SHA-256 of `report.json` is
`fae2919c77496385bc54e6383d7d9b3f2f149dab7a83b9261ff425831cc52c93`.

## Reproduction

The replay script checks out both commits by hash from the internal repository, whose history
the public repository does not carry, so it stays in the internal repository. The provenance
above (commits, provider release, `report.json` SHA-256) is what a rerun there is checked against.
