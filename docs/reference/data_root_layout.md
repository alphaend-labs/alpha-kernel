English | [简体中文](data_root_layout.zh-CN.md)

# Data root layout

The directories below all live under the data root `${data_root}`. Configs write paths as `${data_root}/...`; the root
is taken from `--set paths.data_root=...`, then the `ALPHA_KERNEL_DATA_ROOT` environment variable, then
`paths.data_root` in a config (see "Path root placeholders" in SPEC-0001). Checked-in configs carry no default root:
every machine sets its own, usually through the environment variable.
Below, `$ALPHA_KERNEL_DATA_ROOT` stands for that root.

## Directories

- `qlib_data/`
  - The Qlib source data (provider data).
  - In use: `$ALPHA_KERNEL_DATA_ROOT/qlib_data/cn_data`

- `raw/`
  - Raw copies, not cleaned.

- `processed/`
  - Cleaned intermediate data (reusable, but not the final training input).

- `features/`
  - Panel-level features and their metadata.
  - Key files:
    - `alpha158_csi500.parquet`
    - `alpha158_csi500_portfolio_v1.parquet`
    - `alpha158_feature_mapping.json`
    - `alpha158_feature_mapping_portfolio_v1.json`

- `datasets/`
  - Samples the models read directly (windowed results).
  - Key files:
    - `alpha158_csi500_lookback40.npz`
    - `alpha158_csi500_lookback40_portfolio_v1.npz`

- `reports/`
  - Data checks and quality reports.
  - Key files:
    - `data_check_report.txt`
    - `alpha158_data_check_report_portfolio_v1.txt`

- `outputs/`
  - Run summaries and pipeline outputs.
  - Key files:
    - `data_pipeline_summary.json`

## Key files

- `features/alpha158_csi500.parquet`
  - Columns: `datetime`, `instrument`, `alpha_001...alpha_158`, `close`, `label_*`, `split`
  - Use: panel analysis, label checks, split alignment checks

- `features/alpha158_csi500_portfolio_v1.parquet`
  - Columns: `datetime`, `instrument`, `alpha_001...alpha_158`, `open/close/volume/amount`, `is_*_flag`, `label_*`, `split`
  - Use: read directly by the `portfolio_v1` backtest as its execution panel; also works for building training windows

- `features/alpha158_feature_mapping.json`
  - Content: the mapping from Alpha158's original column names to `alpha_001...`
  - Use: tracing features back, aligning across groups

- `datasets/alpha158_csi500_lookback40.npz`
  - Members: `X`, `y`, `instrument`, `datetime`, `split`, `feature_cols`, `label_cols`
  - Use: read directly for training, validation and testing

- `datasets/alpha158_csi500_lookback40_portfolio_v1.npz`
  - Members: the same as the older `npz`, but built from the `portfolio_v1` data config that keeps the execution fields
  - Use: shares one data source with the feature panel the `portfolio_v1` backtest reads

## Suggestions

- For training, read `datasets/*.npz` first
- To inspect features and labels, read `features/*.parquet`
- After every data rebuild, look at `reports/data_check_report.txt` first
