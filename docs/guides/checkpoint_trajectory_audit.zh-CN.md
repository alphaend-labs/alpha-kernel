[English](checkpoint_trajectory_audit.md) | 简体中文

# Checkpoint 轨迹审计

这个诊断流程衡量的是：在一条固定的训练轨迹上，验证集指标对之后 test 期的预测指标和策略指标是否仍有参考价值。它不改变正式的 best.pt 选择规则。

## 1. 保留每个 epoch 的 checkpoint

在 PyTorch 训练配置里加上这个可选段：

    train:
      checkpointing:
        retain_epochs: true
        interval: 1
        include_optimizer_state: false

默认是 retain_epochs: false。保留的文件写到：

    <run_dir>/checkpoints/epochs/epoch_0001.pt

这些文件标有 diagnostic_only: true，包含模型状态和该 epoch 观察到的验证指标，通常不含优化器状态。常规的 best.pt 和 last.pt 产物不变。

第一次完整审计提供了一份可复现的 PatchTST 轨迹配置。它固定已有的 Alpha158/CSI500/多 horizon 数据契约，保留全部 50 个 epoch：

    uv run model-bench \
      --config packages/model-bench/configs/experiment/daily_alpha158_checkpoint_audit_patchtst_h123.yaml \
      --stage train

有意选 PatchTST，是因为之前的消融显示它的策略指标波动比较大。50 个只含权重的 checkpoint 仍可能占用几 GB；审计产物看完并归档后，删掉保留的 epoch 文件。

## 2. 运行事后审计

训练完成后：

    uv run model-bench checkpoint-audit /path/to/run \
      --device cuda:1

默认只重放 ``valid`` 和 ``test`` 两个切分，计算预测诊断，不跑配置里的回测。明确需要训练期诊断时加 ``--split train``；只有确实要做（代价很高的）逐 epoch 策略评估时才加 ``--backtest``。只有需要逐 epoch 的预测 parquet 文件时才用 ``--save-predictions``，这些文件可能很大。命令行每个 checkpoint 输出一行 INFO 进度，回落警告以 ``model_bench.checkpoint_audit`` logger 名开头。

审计在加载任何 checkpoint 之前，先核对 config digest 和 diagnostic-only 标记。它复用源 run 解析出的模型、数据加载器、因子指标和配置的回测引擎。

## 3. 输出

审计写到 <run_dir>/checkpoint_audit/ 下：

- epoch_metrics.parquet：按 epoch、切分、指标组和 horizon 整理的标量指标。
- daily_metrics.parquet：逐日 Pearson IC、Rank IC、观测数、预测值 / 目标值的离散度，以及可用的组合诊断。
- correlations.parquet：预先登记的验证轨迹与 test 轨迹之间的 Pearson 和 Spearman 关系。
- rank_consistency.parquet：按 loss、IC 和 Rank IC，验证集与 test 前 20% checkpoint 集合的重合度。
- summary.json：源 run 的身份信息和明确的 diagnostic_only 警告。

主要关注的关系是：验证 loss / 预测指标与 test 对应指标，验证预测指标与 test 信息比率，以及最近 20/60 个交易日的验证汇总与之后的 test 指标。RankIC 取自评估器的规范因子指标表。如果这张表里某个请求的 horizon 整个没有行，审计会发出警告，并回落到同一个 factor-kernel Spearman 原语；某个 horizon 存在、只是其中个别日期缺失时，缺失的日期保持缺失。

## 4. 如何解读

各个 epoch 是一条相关的轨迹，不是独立观测。这些相关性只是描述性的，在修改模型选择策略之前，应当在多个 seed 和向前推进的时间切分上重复验证。test 指标是事后诊断，不得用来从同一个 run 里提拔 checkpoint。任何后续决策都要保留一段最终的、未被碰过的留出数据。
