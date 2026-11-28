[English](data_root_layout.md) | 简体中文

# 数据根目录布局

下面的目录都位于数据根 `${data_root}` 下。配置里的路径写成 `${data_root}/...`，根目录的取值顺序是：
`--set paths.data_root=...`，其次环境变量 `ALPHA_KERNEL_DATA_ROOT`，最后是配置里的 `paths.data_root`
（见 SPEC-0001「路径根占位符」）。入库的配置不带默认根，每台机器自己设置（通常是环境变量）。
下文用 `$ALPHA_KERNEL_DATA_ROOT` 表示这个根。

## 目录说明

- `qlib_data/`
  - Qlib 原始数据源目录（provider 数据）。
  - 当前使用：`$ALPHA_KERNEL_DATA_ROOT/qlib_data/cn_data`

- `raw/`
  - 原始拷贝，未清洗数据。

- `processed/`
  - 清洗后的中间数据（可复用但非最终训练输入）。

- `features/`
  - 面板级特征数据与元数据。
  - 当前关键文件：
    - `alpha158_csi500.parquet`
    - `alpha158_csi500_portfolio_v1.parquet`
    - `alpha158_feature_mapping.json`
    - `alpha158_feature_mapping_portfolio_v1.json`

- `datasets/`
  - 模型直接读取的样本数据（窗口化结果）。
  - 当前关键文件：
    - `alpha158_csi500_lookback40.npz`
    - `alpha158_csi500_lookback40_portfolio_v1.npz`

- `reports/`
  - 数据检查与质量报告。
  - 当前关键文件：
    - `data_check_report.txt`
    - `alpha158_data_check_report_portfolio_v1.txt`

- `outputs/`
  - 运行摘要与流程输出。
  - 当前关键文件：
    - `data_pipeline_summary.json`

## 关键文件说明

- `features/alpha158_csi500.parquet`
  - 字段：`datetime`、`instrument`、`alpha_001...alpha_158`、`close`、`label_*`、`split`
  - 用途：面板数据分析、标签检查、split 对齐检查

- `features/alpha158_csi500_portfolio_v1.parquet`
  - 字段：`datetime`、`instrument`、`alpha_001...alpha_158`、`open/close/volume/amount`、`is_*_flag`、`label_*`、`split`
  - 用途：供 `portfolio_v1` 回测直接作为执行面板使用，同时也兼容训练窗口构造

- `features/alpha158_feature_mapping.json`
  - 内容：Alpha158 原始列名到 `alpha_001...` 的映射
  - 用途：特征可追溯、跨组对齐

- `datasets/alpha158_csi500_lookback40.npz`
  - 字段：`X`、`y`、`instrument`、`datetime`、`split`、`feature_cols`、`label_cols`
  - 用途：训练/验证/测试直接读取

- `datasets/alpha158_csi500_lookback40_portfolio_v1.npz`
  - 字段：与旧版 `npz` 一致，但来源于保留执行字段的 `portfolio_v1` 数据配置
  - 用途：与 `portfolio_v1` 回测使用的 feature panel 保持同一份数据来源

## 使用建议

- 训练优先读取：`datasets/*.npz`
- 特征与标签排查读取：`features/*.parquet`
- 每次重跑数据后先看：`reports/data_check_report.txt`
