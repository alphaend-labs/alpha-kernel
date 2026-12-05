"""Simplified Chinese text for the generated dataset catalog.

``datasets.yaml`` is the contract shared with the upstream warehouse, and its
English prose is authoritative. The Chinese text lives here rather than in the
YAML so that a wording change on either side never touches the contract the
producer reads.

Each entry records ``en_digest``, a digest of the English text it translates
(see ``english_text_digest``). A test compares it with the live catalog, so an
English edit without a matching Chinese edit fails instead of leaving a stale
translation behind. After updating a translation, set ``en_digest`` to the
value the failing test reports.
"""

from __future__ import annotations

import hashlib
import json
from typing import TypedDict

from .spec import DatasetSpec


class DatasetTextZh(TypedDict):
    en_digest: str
    title: str
    description: str
    coverage_note: str
    columns: dict[str, str]


def english_text_digest(dataset: DatasetSpec) -> str:
    """Digest of the English prose of one dataset: title, description, coverage note, columns."""
    payload = [
        dataset.title.strip(),
        dataset.description.strip(),
        dataset.known_coverage.note.strip(),
        [[column.name, column.description.strip()] for column in dataset.columns],
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


_DATETIME = "交易日，交易所当地时间零点。"
_INSTRUMENT = "规范化后的 qlib 代码。"

DATASET_TEXT_ZH: dict[str, DatasetTextZh] = {
    "reference_status": {
        "en_digest": "08a9e4b9c6c6",
        "title": "每日可交易性参考（停牌 / ST / 涨跌停价）",
        "description": (
            "可交易性过滤用到的逐标的每日交易状态。每只上市标的每个交易日一行"
            "（网格是完整的：停牌日也有一行，价格为 NULL）。可交易的定义是 "
            "`has_bar AND NOT paused`：只看 `paused` 会漏报长期停牌，因为上游的停牌数据"
            "不是每天一行。所有价格都是交易所原始价格，不要拿它们和复权收盘价比较。"
        ),
        "coverage_note": (
            "instrument_daily_status 从这一天开始（Tushare stk_limit）。2008-01-02 之前 "
            "has_bar 为 NULL，因为日线从那天开始。请求起点之前的日期不返回任何行，到了下游"
            "会表现成一个看似无关的 join 失败，而不是明确的缺口，所以连接器必须报告覆盖范围。"
        ),
        "columns": {
            "datetime": _DATETIME,
            "instrument": _INSTRUMENT,
            "paused": (
                "停牌数据里记录的全天停牌。盘中临时停牌不算 paused。判断可交易性要和 "
                "has_bar 一起用。"
            ),
            "has_bar": (
                "该标的当天有日线。日线未覆盖的日期（2008-01-02 之前）为 NULL，必须当作"
                "「未知」，不能当作 false。"
            ),
            "is_st": "ST / *ST 特别处理标记（以当日为准）。",
            "high_limit": (
                "当日涨停价，交易所原始价格。停牌日和 limit_exempt 日为 NULL；NULL 不是 0，"
                "也不表示触及涨跌停。"
            ),
            "low_limit": "当日跌停价，交易所原始价格；NULL 的含义同上。",
            "pre_close": "涨跌停价据以计算的前收盘价（交易所除权口径），原始价格。",
            "limit_exempt": (
                "当天不设涨跌幅限制（科创板 / 注册制创业板上市前五日、北交所上市首日、"
                "复牌首日、退市整理期首日）。这些日子涨跌停价为 NULL。"
            ),
            "limit_exempt_basis": (
                "limit_exempt 的生产方来源标签。vendor_sentinel / listing_rule 与 true 搭配；"
                "none_unchecked / none_bar_checked 与 false 搭配。causal_open 接受这些组合，"
                "但拒绝由同一交易日行情推断出的 bar_breach 豁免。none_bar_checked 仍只是"
                "事后审计标签；没有任何来源标签能证明历史上的发布时间或系统接收时间。"
            ),
        },
    },
    "daily_bar": {
        "en_digest": "99c094744117",
        "title": "日线 OHLCV，交易所原始价格",
        "description": (
            "每只标的每个有成交的交易日一行；停牌日没有行（完整网格请用 reference_status）。"
            "价格是交易所原始价格，成交量单位为股，成交额单位为人民币元。复权请用 "
            "adjustment_factor。"
        ),
        "coverage_note": "从 2008-01-02 起回填；更早的年份尚未导入。",
        "columns": {
            "datetime": _DATETIME,
            "instrument": _INSTRUMENT,
            "open": "原始开盘价。",
            "high": "原始最高价。",
            "low": "原始最低价。",
            "close": "原始收盘价。",
            "pre_close": "交易所除权口径的前收盘价。",
            "volume": "成交量，单位为股。",
            "amount": "成交额，单位为人民币元。",
        },
    },
    "adjustment_factor": {
        "en_digest": "2bbe7bd11d8a",
        "title": "后复权因子",
        "description": (
            "后复权（累积）因子，上市时为 1，在除权除息日跳变；历史值从不改写。"
            "后复权价 = 原始价 × factor(t)；以 T 日为基准的前复权价 = 原始价 × factor(t) / "
            "factor(T)，在读取时计算，因此存储里不含未来信息。"
        ),
        "coverage_note": "与 daily_bar 一起从 2008-01-02 起回填。",
        "columns": {
            "datetime": _DATETIME,
            "instrument": _INSTRUMENT,
            "adj_factor": "后复权因子。",
        },
    },
    "industry_membership": {
        "en_digest": "62523bfc8d13",
        "title": "时点行业分类归属",
        "description": (
            "按分类体系记录标的在某个日期区间内属于哪个行业。之所以存成区间，是因为归属会变"
            "（重新分类、上市、分类标准修订）；连接器按 as-of 规则展开成日频表，绝不用快照"
            "往回填充，那会造成未来信息泄漏。所以区间形式是契约本身，不是实现上的选择。"
            "与数据来源无关：返回区间记录的提供方（聚宽 get_history_industry、Tushare "
            "index_member_all）和只提供当前快照的提供方（AkShare）都落到这里，用 "
            "`derivation` 区分。"
        ),
        "coverage_note": (
            "已导入的分类体系只有 sw_l1 / sw_l2 / sw_l3（申万一至三级，来源 tushare "
            "index_member_all，derivation 为 interval_record；5,897 只标的，区间从各标的"
            "上市日开始，最早为 1984-05-09）。历史已按申万 2021 版代码重新编码，所以整个"
            "时间范围用同一套代码。jq_l1 / jq_l2 / zjw 已声明但未导入（聚宽账号已过期）。"
            "导入时强制的不变式：左闭右开区间；同一（分类体系, 标的）内区间不重叠，且最多"
            "一个未结束的区间；代码已规范化；枚举值封闭。"
        ),
        "columns": {
            "instrument": _INSTRUMENT,
            "taxonomy": (
                "分类体系，封闭集合：sw_l1 / sw_l2 / sw_l3（申万一至三级）、jq_l1 / jq_l2"
                "（聚宽）、zjw（证监会；2024-02-08 起改用中国上市公司协会标准）。层级是名字"
                "的一部分，所以没有单独的层级列。"
            ),
            "industry_code": (
                "分类体系内的行业代码（申万 801120、证监会 C15）。代码会随分类标准修订而变"
                "（申万 2014-02-20 与 2021-12-11、聚宽 2021-12-13），所以跨修订日比较代码"
                "没有意义；逐日的截面不受影响。"
            ),
            "industry_name": "代码对应的可读名称，为方便阅读冗余存放。",
            "valid_from": "归属开始生效的第一天（含）。",
            "valid_to": (
                "结束日（不含）；为空表示仍然有效。提供方给的是含当日的结束日时（聚宽 "
                "end_date），导入时后移一天，保证各处都是规范的左闭右开形式。"
            ),
            "derivation": (
                "提供方直接返回区间时为 interval_record；通过比较相邻两天的快照推断出区间时"
                "为 snapshot_diff。需要提供方背书的历史的回测，可以只用 interval_record。"
            ),
            "from_censored": (
                "valid_from 是首次观测到的快照日、而不是真实纳入日时为 true（仅限快照比较类来源）。"
            ),
            "source": "产出这一行的提供方：joinquant / akshare / tushare。",
        },
    },
    "index_membership": {
        "en_digest": "a97a648fa3ce",
        "title": "时点指数成分",
        "description": "按日 as-of 的成分归属，区间为左闭右开的时点区间，并带来源记录。",
        "coverage_note": "中证 500 从 2007-01-15 开始。",
        "columns": {
            "index_code": "规范化的指数代码。",
            "instrument": _INSTRUMENT,
            "valid_from": "成分开始日（含）。",
            "valid_to": "成分结束日（不含）；NULL 表示当前仍是成分。",
            "derivation": "成分区间的推导方式。",
            "from_censored": "来源历史是否把这个区间左截断了。",
            "source": "成分数据来源。",
            "source_batch_id": "生产方批次标识。",
            "ingested_at": "生产方导入时间戳。",
        },
    },
    "float_market_cap": {
        "en_digest": "ced024b61b62",
        "title": "每日自由流通市值",
        "description": (
            "每只标的每天的自由流通市值。它是行业 / 规模中性化的第二个回归变量；由消费方"
            "自己取 log()，数据集保持货币单位，这样也能用于按规模分组。"
        ),
        "coverage_note": (
            "从 2008-01-02 起回填（Tushare daily_basic 本身可追溯到 2000 年）。与 "
            "industry_membership 同一提供方、同一标的范围（Tushare，数据仓库的证券主表），"
            "所以两个回归变量能对齐。"
        ),
        "columns": {
            "datetime": _DATETIME,
            "instrument": _INSTRUMENT,
            "float_market_cap": (
                "自由流通市值，单位人民币元：取上游数据仓库的 instrument_daily_basic.free_mv "
                "= free_share × close，其中 free_share 是 Tushare 的自由流通股本（剔除大股东"
                "锁定持股等）。同一张表还有 circ_mv（交易所口径流通市值）和 total_mv，供想用"
                "其它分母的消费方使用；它们以下面两个可空列提供，消费方按字段名而不是按表来选"
                "分母。"
            ),
            "circ_market_cap": (
                "交易所口径流通市值，单位人民币元（上游数据仓库的 "
                "instrument_daily_basic.circ_mv）。可选分母；提供方没有值时为 NULL。"
            ),
            "total_market_cap": (
                "总市值，单位人民币元（上游数据仓库的 instrument_daily_basic.total_mv）。"
                "可选分母；提供方没有值时为 NULL。"
            ),
        },
    },
    "instrument_code_map": {
        "en_digest": "236ce13ae622",
        "title": "供应商代码到数据仓库标的的映射（北交所 920 及其它换码）",
        "description": (
            "交易所换码后仍指向同一个数据仓库标的的历史供应商代码。对 qlib CN 镜像不能按"
            "交易日做 as-of：该镜像把历史**拆**到新旧两个代码上（旧序列结束，新序列作为另一个"
            "标的开始），所以两种 vendor_code 写法都必须解析到同一个数据仓库标的。拆分日期"
            "不唯一，间隔也不固定，不要把 2025-10-09 硬编码成唯一的切换日。原生在 920 号段"
            "上市的代码不会被改写。"
        ),
        "coverage_note": (
            "248 只北交所股票被映射到 920 号段。观察到的「旧代码结束 → 新代码开始」并非同一天："
            "241 只是 2025-09-30 → 2025-10-09，6 只是 2025-04-30 → 2025-05-06，1 只"
            "（BJ839680 → BJ920680）间隔约 3 个月（2025-09-12 → 2025-12-11）。数据仓库批次 "
            "im-ts-20260904T1528。"
        ),
        "columns": {
            "instrument": (
                "数据仓库的规范标的，和所有 instrument 列一样以 qlib 形式交付（源表存的是"
                "聚宽 / MIC 写法，连接器在输出时转换）。"
            ),
            "vendor": "发出 vendor_code 的供应商：tushare / joinquant / wind / myquant。",
            "vendor_code": "在 [valid_from, valid_to) 期间使用的供应商代码写法。",
            "valid_from": (
                "这个 vendor_code 区间的开始（含）。为与上游数据仓库的 DDL"
                "（`Nullable(Date)`）一致而允许为空；为空表示开始日未知。"
            ),
            "valid_to": "结束日（不含）；为空表示仍在使用。不作为 qlib 镜像 join 的 as-of 键。",
            "source": "这一行存在的原因；北交所 920 换码用 source=code_change。",
        },
    },
    "instrument_master": {
        "en_digest": "4e1f452d66aa",
        "title": "上市证券主表（类型、上市区间）",
        "description": (
            "每个数据仓库标的一行，记录证券类型和上市区间。这是「哪些代码是股票」的独立定义："
            "分钟线和逐笔行情包含交易所里所有有成交的代码（ETF、LOF、可转债、B 股、回购，"
            "每天约 2,200 个），而且不能用 `reference_status` 来区分它们，因为股票缺了状态行"
            "是数据缺陷，不代表它是另一种类型。只要股票的消费方按交易日取 "
            "`security_type IN (Common Stock, Depositary Receipt)`（CDR 689009 像股票一样"
            "交易，也有状态行）。区间是左闭右开的 `[list_date, delist_date)`：`delist_date` "
            "是该代码不再交易的第一天（最后一条状态行在前一天），`list_date` 是第一个有状态"
            "行的日子。"
        ),
        "coverage_note": (
            "截至上游数据仓库批次 im-ts-20260917T1246，共 5,903 只标的（5,564 只上市、338 只"
            "退市、1 只 CDR）；每只标的一行，list_date 从不为空。2025-05-06 / 2025-05-30 与 "
            "reference_status 对过账：两个集合只差那只 CDR。"
        ),
        "columns": {
            "instrument": _INSTRUMENT,
            "name": "当前证券简称，为方便阅读冗余存放。",
            "security_type": (
                "上游数据仓库从 Tushare 导入时的封闭集合：Common Stock / Depositary Receipt。"
                "基金、债券和回购根本不在这张表里：不在表里就表示「不是上市股票」。"
            ),
            "list_status": "L（上市）/ D（退市）；当且仅当 delist_date 有值时为 D。",
            "list_date": "第一个交易日（含）。",
            "delist_date": "第一个不再交易的日子（不含）；为空表示仍在上市。",
            "source": "产出这一行的提供方：tushare。",
        },
    },
}
