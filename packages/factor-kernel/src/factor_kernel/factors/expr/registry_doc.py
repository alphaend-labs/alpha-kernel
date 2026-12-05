"""Render the human-readable operator registry table from the Python source of truth.

Since internal #103 emptied ``registry/operator_registry.yaml`` (Python
``DEFAULT_OPERATOR_REGISTRY`` is the single source of truth), the generated doc at
``docs/generated/operator_registry.md`` must be produced from the registry itself
rather than the (now empty) YAML. ``scripts/build_operator_registry_doc.py`` is the
CLI wrapper; a freshness test asserts the checked-in doc equals this output.

The same renderer writes the Simplified Chinese version,
``docs/generated/operator_registry.zh-CN.md``. Only the prose, the column headers and the
description column are translated; every other cell is an identifier that code, the
capability query and SPEC-0005 spell the same way, so both tables carry identical values.
"""

from __future__ import annotations

from ..specs import (
    RecursiveMissingSemantics,
    RollingDropMissingSemantics,
    RollingPropagateMissingSemantics,
)
from .capabilities import NUMERIC_BACKEND_CAPABILITIES
from .operators import DEFAULT_OPERATOR_REGISTRY
from .registry_doc_zh import OPERATOR_DESCRIPTIONS_ZH

LANGUAGES = ("en", "zh-CN")

# A generated document pair follows the bilingual-docs convention: the first line switches
# to the other language.
_SWITCH_LINES = {
    "en": "English | [简体中文](operator_registry.zh-CN.md)\n\n",
    "zh-CN": "[English](operator_registry.md) | 简体中文\n\n",
}

_HEADER_EN = (
    "# Operator Registry\n\n"
    "Generated from `factor_kernel.factors.expr.operators.DEFAULT_OPERATOR_REGISTRY` and "
    "`factor_kernel.factors.expr.capabilities.NUMERIC_BACKEND_CAPABILITIES` (the single "
    "sources of truth). Regenerate with `python scripts/build_operator_registry_doc.py`.\n\n"
    "`Backend` says where the operator's *definition* comes from: a Qlib expression, a "
    "pandas post-step, a hand-written kernel, or a rewrite into other operators. "
    "`Numeric backend` answers the orthogonal question of which "
    "`FactorRunSpec.execution_backend` values have an approved local implementation once "
    "the planner has decided to materialize the node locally -- it does not say whether "
    "the planner keeps the node local rather than delegating it to Qlib. `numpy+pandas` "
    "usually means both backends share one matrix kernel, so the `execution_backend` "
    'switch changes nothing for that node; `pandas` means `execution_backend="numpy"` '
    "falls back for the portion containing it. `lowered` operators are rewritten before "
    "planning, so their expansion carries the backends instead, and a blank cell means no "
    "local implementation is declared at all -- today those are exactly the operators that "
    "are not runnable yet.\n\n"
    "| Name | Scope | Arity | Backend | Numeric backend | Qlib | Support | Constraints | Missing semantics | Description |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)

_HEADER_ZH = (
    "# 算子注册表\n\n"
    "由 `factor_kernel.factors.expr.operators.DEFAULT_OPERATOR_REGISTRY` 和 "
    "`factor_kernel.factors.expr.capabilities.NUMERIC_BACKEND_CAPABILITIES`（唯一的事实来源）"
    "生成。重新生成：`python scripts/build_operator_registry_doc.py`。\n\n"
    "本表与英文版逐格对应：只有说明文字、列名和「说明」一列是中文，其余格子都是代码、"
    "能力查询和 SPEC-0005 里同样写法的标识符。算子的含义以英文 `description` 为准，"
    "中文说明是它的翻译。\n\n"
    "「定义来源」说的是算子的*定义*从哪来：Qlib 表达式（`qlib`）、pandas 后处理（`pandas`）、"
    "手写内核（`custom`）、改写成其他算子（`rewrite`），或 TA-Lib（`talib`）。"
    "「数值后端」回答的是另一个正交的问题：一旦规划器决定在本地物化这个节点，"
    "`FactorRunSpec.execution_backend` 的哪些取值有获批的本地实现；它不说明规划器会把节点"
    "留在本地还是交给 Qlib。`numpy+pandas` 通常表示两个后端共用同一份矩阵内核，"
    "所以 `execution_backend` 开关对这个节点没有区别；`pandas` 表示 "
    '`execution_backend="numpy"` 时包含它的那一块会回退到 pandas。`lowered` 的算子在规划前'
    "就被改写，由改写后的展开式决定后端；空白表示没有声明任何本地实现，目前恰好就是那些还"
    "不能执行的算子。\n\n"
    "其余几列的取值：「作用域」`time_series` 时序、`cross_sectional` 截面、`elementwise` 逐元素、"
    "`logical` 逻辑；「元数」`unary` / `binary` / `ternary` / `variable` 是一元、二元、三元和"
    "可变参数；「支持级别」`native` 已实现、`pandas_post` 在 kernel 内做 pandas 后处理、"
    "`planned` 已登记但还不能执行；「缺失语义」写的是窗口按什么推进、窗口里的缺失值是排除"
    "（`drop_missing`）还是传播（`propagate_missing`），递归算子在断档处怎么处理，"
    "`inherits` 表示沿用另一个算子的声明，`lowered DAG` 表示规划前改写成其他算子的组合，"
    "`unresolved (not runnable)` 表示算子还不能执行、没有声明缺失语义，各取值的含义见 SPEC-0005。"
    "「约束」里的 `window >= n` 是窗口长度的下限。\n\n"
    "| 名称 | 作用域 | 元数 | 定义来源 | 数值后端 | Qlib | 支持级别 | 约束 | 缺失语义 | 说明 |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)

# Rolling operators take the window as an ordinary argument, so declared arity is
# also the argument count that disambiguates capabilities registered under two
# node shapes for the same name.
_ARITY_ARG_COUNTS = {"unary": 1, "binary": 2, "ternary": 3}


def _render_missing_semantics(name: str) -> str:
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)
    if spec.missing_semantics_source is not None:
        return f"inherits `{spec.missing_semantics_source}`"
    if spec.lower_before_planning:
        return "lowered DAG"
    declaration = spec.missing_semantics
    if isinstance(declaration, RollingDropMissingSemantics):
        return f"rolling: {declaration.clock} / drop_missing / {declaration.output}"
    if isinstance(declaration, RollingPropagateMissingSemantics):
        return "rolling: propagate_missing"
    if isinstance(declaration, RecursiveMissingSemantics):
        return (
            f"recursive: {declaration.transition} / {declaration.output} / "
            f"{declaration.eligibility}"
        )
    if spec.window_semantics in {"rolling", "recursive"} and not spec.is_runnable:
        return "unresolved (not runnable)"
    return ""


def _render_numeric_backends(name: str) -> str:
    """Return the numeric backends with an approved local implementation.

    Arity matters because one name can be registered under two node shapes:
    ``MEAN`` is cross-sectional as a unary call but rolling as a binary one, and
    only the rolling reading is the registry's ``MEAN``.
    """
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)
    if spec.lower_before_planning:
        return "lowered"
    num_args = _ARITY_ARG_COUNTS.get(spec.arity)
    backends = {
        capability.backend
        for capability in NUMERIC_BACKEND_CAPABILITIES
        # Capabilities with an empty ``operators`` tuple own a whole node kind
        # (literals, parenthesized groups) rather than a named operator, so they
        # must not be read as covering every registry name.
        if name in capability.operators
        and (num_args is None or capability.min_args is None or capability.min_args <= num_args)
        and (num_args is None or capability.max_args is None or num_args <= capability.max_args)
    }
    return "+".join(sorted(backends))


def render_operator_registry_markdown(language: str = "en") -> str:
    """Return the full markdown document for the operator registry table.

    ``language`` is ``"en"`` (``operator_registry.md``) or ``"zh-CN"``
    (``operator_registry.zh-CN.md``). A Chinese render raises on an operator without a
    Chinese description instead of falling back to English.
    """
    if language not in LANGUAGES:
        raise ValueError(f"language must be one of {LANGUAGES}, got {language!r}")
    if language == "zh-CN":
        missing = [
            name
            for name, _ in DEFAULT_OPERATOR_REGISTRY.items()
            if name not in OPERATOR_DESCRIPTIONS_ZH
        ]
        if missing:
            raise ValueError(
                "operators without a Chinese description in registry_doc_zh: " + ", ".join(missing)
            )
    rows = [
        "| `{name}` | {scope} | {arity} | {backend} | {numeric_backend} | {qlib} | {support} | "
        "{constraints} | {missing_semantics} | {description} |".format(
            name=spec.name,
            scope=spec.scope,
            arity=spec.arity,
            backend=spec.backend,
            numeric_backend=_render_numeric_backends(spec.name),
            qlib=spec.qlib_name or "",
            support=spec.support_level,
            constraints=(f"`window >= {spec.min_window}`" if spec.min_window is not None else ""),
            missing_semantics=_render_missing_semantics(spec.name),
            description=(
                OPERATOR_DESCRIPTIONS_ZH[spec.name] if language == "zh-CN" else spec.description
            ),
        )
        for _, spec in DEFAULT_OPERATOR_REGISTRY.items()
    ]
    header = _HEADER_ZH if language == "zh-CN" else _HEADER_EN
    return _SWITCH_LINES[language] + header + "\n".join(rows) + "\n"
