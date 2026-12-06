[English](README.md) | 简体中文

# data-connector

流程读取的每个数据集，都只有一种消费契约，与数据由哪个来源产出无关。

使用方要的是**数据集**（`industry_membership`），而不是**来源**（某张 ClickHouse 表、某个 parquet 路径、某个 qlib bin 目录）。目录（catalog）声明数据集是什么；connector 负责让各个来源满足这份声明。

## 读取数据集

```python
import os

from data_connector import get_dataset
from data_connector.connectors import ClickHouseConnector, ClickHouseSettings, ParquetConnector

live = ClickHouseConnector(ClickHouseSettings.from_mapping({"host": "…", "database": "quant_ods"}))
store = ParquetConnector(f"{os.environ['ALPHA_KERNEL_DATA_ROOT']}/datasets")

frame = get_dataset(
    "industry_membership",
    connector=store,
    start="2024-01-01",
    end="2024-12-31",
    filters={"taxonomy": "sw_l1"},
)
frame.attrs["provenance"]  # dataset / version / source / query_digest / fetched_at / rows
```

`get_dataset` 是唯一的读取形态。快照类数据集按 `datetime` 取 `start`/`end`
日期窗口；事件类数据集取时间戳（只给日期表示整天）；区间类数据集取一个窗口（与窗口重叠的区间）或
`as_of`（在该日期有效的区间）。`filters`（等值）和 `ranges`（数值列上的比较）在来源端、排序之前执行；`limit`
在按键排序之后限制行数。返回的每个 frame 都按目录里的列顺序、声明的 dtype、qlib 代码和不带时区的交易所本地时间戳给出；
违反契约的来源（非空列出现 NULL、缺列）直接报错，不会把数据交给使用方。

服务器地址和凭据从环境变量读取（`CH_HOST` / `CH_USERNAME` / `CH_PASSWORD`，与上游数据仓库用的键相同）；凭据从不从 YAML 读，映射里的 `host` 只用来覆盖 `CH_HOST`。

## 物化

回测需要冻结的输入，而上游数据仓库的 `*_current` 视图每天都在变。预期的路径是上游 → 物化的 parquet → 只读的使用方：

```bash
uv run model-bench dataset materialize --dataset reference_status \
    --root $ALPHA_KERNEL_DATA_ROOT/datasets --start 2018-01-01 --end 2024-12-31
uv run model-bench dataset inspect --dataset reference_status --root $ALPHA_KERNEL_DATA_ROOT/datasets
```

物化库的布局是 `<root>/<dataset>/v<version>/data.parquet`，带
`artifact_spec = "<dataset>/v<version>"` 标记和每次拉取的来源记录。
再次物化时按目录声明的行键 upsert；`--replace` 整体覆盖。写文件是原子的，但 upsert 本身不是事务：同一个数据集同一时间只从一个进程物化（并发 upsert 以最后写入者为准）。
`ParquetConnector` 从不回落到线上表：物化库里没有的数据集会明确报错，并写出上面那条命令。

## 目录

```python
from data_connector.catalog import catalog_path, get_dataset_spec, load_catalog

spec = get_dataset_spec("industry_membership")
spec.spec_id  # 'industry_membership/v1'
spec.temporal_semantics  # 'interval' — connectors expand as-of, never back-fill
spec.key_columns  # ('taxonomy', 'instrument', 'valid_from') — row identity
spec.column_names  # ('instrument', 'taxonomy', 'industry_code', ...)
catalog_path()  # the packaged YAML, for producers that validate against it
```

目录声明了 8 个日频数据集：`reference_status`、`daily_bar`、
`adjustment_factor`、`industry_membership`、`index_membership`、
`float_market_cap`、`instrument_code_map` 和 `instrument_master`（证券类型和上市区间：「哪些代码是股票」的独立答案）。API 也支持日内和事件级数据集（`materialization: direct_ok`，直接读线上、按时间戳窗口读），只是目前目录里没有登记。
`list_dataset_dates(name, connector=…, start, end)` 从分区回答「这个数据集有哪些交易日」，不读行。
`docs/generated/dataset_catalog.zh-CN.md` 是可读的清单（英文版 `dataset_catalog.md`），有漂移测试守着。

## 为什么目录是随包分发的 YAML

目录是生产方（上游数据仓库负责入库和物化）与使用方（model_bench、alpha-loop）之间的契约。把它放进包里，双方都能通过
`catalog_path()` 拿到同一个文件，不需要约定仓库布局；`factor_kernel.registry` 随包分发 `operator_registry.yaml` 也是同样的理由。

关键的依赖方向：`data_connector.catalog` 不带任何流程依赖（只依赖 PyYAML），所以生产方可以读取自己要遵守的契约，而不必装上一整套训练栈。`get_dataset` 和各个 connector
在 `connectors` extra 后面（pandas + pyarrow）；ClickHouse 客户端在 `clickhouse` extra 后面。

## 修改目录

`datasets.yaml` 是事实来源。改完以后：

```bash
uv run python scripts/build_dataset_catalog_doc.py   # regenerate docs/generated/dataset_catalog{,.zh-CN}.md
uv run pytest packages/data-connector/tests
```

新数据集还需要在
`data_connector/connectors/clickhouse.py`（`BINDINGS`）里写列绑定；测试会拒绝两种情况：目录声称 ClickHouse 能提供、却没有绑定能读的条目，以及产出目录未声明列的绑定。生成文档有漂移测试，改了目录却没重新生成，CI 会失败，而不是带着过时的可读副本发布出去。中文版的说明文字来自 `data_connector/catalog/catalog_doc_zh.py`：数据集或列缺中文文本，或者改了英文却没改对应的中文，测试同样会失败。

契约：[`specs/SPEC-0008-dataset-catalog.md`](../../specs/SPEC-0008-dataset-catalog.md)。
范围边界（2026-10-10 决定）：qlib `.bin`
镜像留在 qlib session（`factor_kernel.data.qlib`）里读，alpha-loop 的
`daily_pv.h5` 仍是它自己的文件，两者都不作为 connector 的来源。日线已经由上游数据仓库以 `daily_bar` 提供。
