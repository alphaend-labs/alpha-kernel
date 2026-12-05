"""Node definedness, kept apart from observation and universe membership.

Three facts about a key are distinct (SPEC-0005): the provider observed it, the
instrument was a universe member that day, and the expression node is defined
there.  These tests pin:

- the ``PanelValue`` / alignment / crop plumbing of the definedness mask;
- the rule every executable primitive derives from its existing semantics;
- an internal universe membership, against pandas oracles built on the member
  cross-sections: first entry, re-entry, history before the output start, the
  two nesting orders of time-series and cross-sectional nodes, and an ``IF``
  that must not turn a non-member day into a real ``0``;
- the audit of what changes without a membership: inputs on one domain are
  untouched; inputs on different domains no longer read the other side's keys
  as defined.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import (
    FactorRunSpec,
    FactorSpec,
    build_execution_plan,
    evaluate_factor_batch,
    evaluate_factor_expression,
)
from factor_kernel.factors.expr.capabilities import NUMERIC_BACKEND_CAPABILITIES
from factor_kernel.factors.expr.definedness import (
    DefinednessMaskInterner,
    DefinednessRuleError,
    UniverseMembership,
    cumulative_any,
    definedness_rule,
    lagged,
    universe_membership_scope,
    window_any,
)
from factor_kernel.factors.expr.field_frame import field_frame_evaluator
from factor_kernel.factors.expr.operators import DEFAULT_OPERATOR_REGISTRY
from factor_kernel.factors.panel import (
    PanelDomain,
    PanelValue,
    align_panel_values,
    crop_panel_value,
)
from factor_kernel.factors.specs import RollingDropMissingSemantics
from factor_kernel.semantics import FactorEvaluationPolicy

pytestmark = pytest.mark.spec("SPEC-0005")

BACKENDS = ("pandas", "numpy")
DATES = pd.bdate_range("2024-01-01", periods=12, name="datetime")
INSTRUMENTS = ["A", "B", "C", "D"]

# A and D are members throughout.  B first enters on day 5.  C leaves on day 4
# and re-enters on day 6, so a 5-row window on day 6 still holds its day 2-3
# ranks while a 3-row window does not.
MEMBERS = pd.DataFrame(True, index=DATES, columns=INSTRUMENTS)
MEMBERS.loc[DATES[:5], "B"] = False
MEMBERS.loc[DATES[4:6], "C"] = False

CLOSE = pd.DataFrame(
    np.random.default_rng(20261205).uniform(5.0, 15.0, size=(len(DATES), len(INSTRUMENTS))),
    index=DATES,
    columns=INSTRUMENTS,
)


def _long(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    out = frame.stack().rename(name).reset_index()
    out.columns = ["datetime", "instrument", name]
    return out


MARKET = _long(CLOSE, "close")
MEMBERSHIP = UniverseMembership.from_long(_long(MEMBERS, "member").query("member"))


def _run_spec(backend: str, *, start: pd.Timestamp = DATES[0], **overrides) -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time=str(start.date()),
        end_time=str(DATES[-1].date()),
        history_policy="instrument_observation_continuity",
        history_start_time=str(DATES[0].date()),
        execution_backend=backend,
        **overrides,
    )


def _member_keys(frame: pd.DataFrame, start: pd.Timestamp = DATES[0]) -> set[tuple]:
    selected = frame.loc[frame.index >= start]
    return {(date, name) for date, row in selected.iterrows() for name, flag in row.items() if flag}


def _evaluate_keys(
    expression: str,
    backend: str,
    *,
    membership: UniverseMembership | None = MEMBERSHIP,
    start: pd.Timestamp = DATES[0],
) -> tuple[pd.DataFrame, set[tuple]]:
    with universe_membership_scope(membership):
        out = evaluate_factor_expression(
            expression,
            _run_spec(backend, start=start),
            qlib_evaluator=field_frame_evaluator(MARKET),
        )
    keys = set(zip(pd.to_datetime(out["datetime"]), out["instrument"], strict=True))
    wide = out.pivot(index="datetime", columns="instrument", values="value")
    return wide, keys


def _member_rank() -> pd.DataFrame:
    return CLOSE.where(MEMBERS).rank(axis=1, pct=True)


def _assert_matches(actual: pd.DataFrame, expected: pd.DataFrame, keys: set[tuple]) -> None:
    for date, name in keys:
        got = actual.at[date, name]
        want = expected.at[date, name]
        if np.isnan(want):
            assert np.isnan(got), (date, name, got)
        else:
            assert got == pytest.approx(want, rel=1e-12, abs=1e-12), (date, name, got, want)


# --- plumbing -------------------------------------------------------------------------


def _domain(mask: list[list[bool]]) -> PanelDomain:
    matrix = np.asarray(mask, dtype=bool)
    return PanelDomain(
        pd.bdate_range("2024-01-01", periods=matrix.shape[1]),
        [f"I{index}" for index in range(matrix.shape[0])],
        matrix,
    )


def test_defined_mask_equal_to_observation_is_stored_as_none() -> None:
    domain = _domain([[True, True, False]])
    value = PanelValue(domain, [[1.0, 2.0, np.nan]], defined_mask=[[True, True, False]])
    assert value.defined_mask is None
    assert value.defined is domain.observation_mask


def test_defined_mask_must_lie_inside_observation_and_hold_nan_elsewhere() -> None:
    domain = _domain([[True, True, False]])
    with pytest.raises(ValueError, match="inside the domain's observation mask"):
        PanelValue(domain, [[1.0, 2.0, np.nan]], defined_mask=[[True, True, True]])
    with pytest.raises(ValueError, match="must hold NaN"):
        PanelValue(domain, [[1.0, 2.0, np.nan]], defined_mask=[[True, False, False]])
    value = PanelValue(domain, [[1.0, np.nan, np.nan]], defined_mask=[[True, False, False]])
    assert value.defined.tolist() == [[True, False, False]]
    assert not value.defined.flags.writeable


def test_alignment_keeps_each_side_undefined_where_it_has_no_key() -> None:
    dates = pd.bdate_range("2024-01-01", periods=3)
    left = PanelValue(PanelDomain(dates, ["A"], [[True, True, False]]), [[1.0, 2.0, np.nan]])
    right = PanelValue(PanelDomain(dates, ["A"], [[False, True, True]]), [[np.nan, 5.0, 6.0]])
    union = align_panel_values(left, right, how="outer_union")
    assert union.domain.observation_mask.tolist() == [[True, True, True]]
    assert union.left_defined_mask.tolist() == [[True, True, False]]
    assert union.right_defined_mask.tolist() == [[False, True, True]]
    inner = align_panel_values(left, right, how="inner_intersection")
    assert inner.domain.observation_mask.tolist() == [[False, True, False]]
    assert inner.left_defined_mask.tolist() == [[False, True, False]]
    assert inner.right_defined_mask.tolist() == [[False, True, False]]


def test_crop_carries_the_defined_mask() -> None:
    domain = _domain([[True, True, True]])
    value = PanelValue(domain, [[np.nan, 2.0, 3.0]], defined_mask=[[False, True, True]])
    cropped = crop_panel_value(value, start_time=domain.dates[0], end_time=domain.dates[1])
    assert cropped.defined.tolist() == [[False, True]]


def test_masks_run_on_each_instrument_own_rows() -> None:
    # Row 0 skips one date, so its observation rows are dates 0, 2, 3, 4.
    domain = _domain([[True, False, True, True, True], [True, True, True, True, True]])
    member = np.array(
        [[False, False, True, False, False], [True, False, False, False, True]], dtype=bool
    )
    assert window_any(member, domain, 2).tolist() == [
        [False, False, True, True, False],
        [True, True, False, False, True],
    ]
    # The first row has nothing to reference and falls back to its own row.
    assert lagged(member, domain, 1).tolist() == [
        [False, False, False, True, False],
        [True, True, False, False, False],
    ]
    assert cumulative_any(member, domain).tolist() == [
        [False, False, True, True, True],
        [True, True, True, True, True],
    ]


def test_mask_interner_shares_equal_masks() -> None:
    interner = DefinednessMaskInterner()
    first = interner.intern(np.array([[True, False]]))
    second = interner.intern(np.array([[True, False]]))
    third = interner.intern(np.array([[False, True]]))
    assert first is second
    assert third is not first
    assert interner.mask_count == 2
    assert interner.resident_bytes == first.nbytes + third.nbytes


# --- every executable primitive resolves one rule -------------------------------------

_SAMPLE_ARGUMENT = {
    "series": "$close",
    "condition": "$close > 1",
    "window": "5",
    "positive_integer": "2",
    "quantile": "0.5",
    "number": "1",
    "decay": "0.9",
    "sequence_length": "10",
    "smoothing_numerator": "1",
    "category_field": "$industry",
}


def test_every_panel_primitive_resolves_one_definedness_rule() -> None:
    resolved: dict[tuple[str, str], str] = {}
    for capability in NUMERIC_BACKEND_CAPABILITIES:
        if capability.value_contract != "panel":
            continue
        for operator in capability.operators or ():
            spec = DEFAULT_OPERATOR_REGISTRY.get(operator)
            if spec is None:
                resolved[(capability.handler_key, operator)] = definedness_rule(
                    capability.handler_key, None
                )
                continue
            arguments = ", ".join(_SAMPLE_ARGUMENT[kind] for kind in spec.argument_kinds)
            plan = build_execution_plan(f"{operator}({arguments})")
            resolved[(capability.handler_key, operator)] = definedness_rule(
                capability.handler_key, plan.root.missing_semantics
            )
    assert resolved[("delay", "DELAY")] == "lag"
    assert resolved[("delta", "DELTA")] == "lag_and_current"
    assert resolved[("rolling_mean", "TS_MEAN")] == "window_any"
    assert resolved[("rolling_zscore", "TS_ZSCORE")] == "current"
    assert resolved[("pandas_rolling", "EMA")] == "cumulative_any"
    assert resolved[("wilder_rma", "RMA")] == "current"
    assert resolved[("cross_sectional", "RANK")] == "cross_sectional"
    assert resolved[("ternary", "IF")] == "select"


def test_an_unknown_time_series_contract_has_no_rule() -> None:
    with pytest.raises(DefinednessRuleError):
        definedness_rule("rolling_mean", None)
    assert (
        definedness_rule(
            "rolling_mean",
            RollingDropMissingSemantics(clock="factual_rows", output="require_current"),
        )
        == "current"
    )


# --- universe membership --------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_root_emits_only_member_keys(backend: str) -> None:
    for expression in ("$close", "TS_MEAN($close, 3)", "RANK($close)"):
        _, keys = _evaluate_keys(expression, backend)
        assert keys == _member_keys(MEMBERS), expression


@pytest.mark.parametrize("backend", BACKENDS)
def test_cross_section_ranks_only_the_day_members(backend: str) -> None:
    actual, keys = _evaluate_keys("RANK($close)", backend)
    _assert_matches(actual, _member_rank(), keys)


@pytest.mark.parametrize("backend", BACKENDS)
def test_time_series_inside_a_cross_section_reads_the_full_history(backend: str) -> None:
    # TS_MEAN runs on every observed close, including B's days before it
    # entered, so B's first member day already has a full window.
    actual, keys = _evaluate_keys("RANK(TS_MEAN($close, 3))", backend)
    expected = CLOSE.rolling(3, min_periods=1).mean().where(MEMBERS).rank(axis=1, pct=True)
    _assert_matches(actual, expected, keys)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("window", [3, 5])
def test_time_series_outside_a_cross_section_reads_only_member_ranks(
    backend: str, window: int
) -> None:
    actual, keys = _evaluate_keys(f"TS_MEAN(RANK($close), {window})", backend)
    expected = _member_rank().rolling(window, min_periods=1).mean()
    _assert_matches(actual, expected, keys)
    # B's first member day averages that day's rank alone: no rank was made up
    # for the days before it entered.
    entry = DATES[5]
    assert actual.at[entry, "B"] == pytest.approx(_member_rank().at[entry, "B"])
    # C re-enters on day 6.  The non-member days hold a clock row each; a
    # 5-row window still reaches its day 2-3 ranks, a 3-row window does not.
    reentry = DATES[6]
    rows = _member_rank()["C"].iloc[6 - window + 1 : 7]
    assert actual.at[reentry, "C"] == pytest.approx(rows.mean())


@pytest.mark.parametrize("backend", BACKENDS)
def test_condition_on_a_non_member_day_is_not_false(backend: str) -> None:
    actual, keys = _evaluate_keys("TS_MEAN(IF(RANK($close) > 0.5, 1, 0), 3)", backend)
    rank = _member_rank()
    condition = (rank > 0.5).astype(float).where(rank.notna())
    _assert_matches(actual, condition.rolling(3, min_periods=1).mean(), keys)
    entry = DATES[5]
    # Reading the two days before entry as 0 would give a third of this.
    assert actual.at[entry, "B"] == condition.at[entry, "B"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_lag_reads_the_definedness_of_the_referenced_row(backend: str) -> None:
    actual, keys = _evaluate_keys("IF(DELAY(RANK($close), 1) > 0.5, 1, 0)", backend)
    rank = _member_rank()
    previous = rank.shift(1)
    # The history boundary has nothing to reference: a defined missing value,
    # as for a raw field, so the condition is a real 0 there.
    referenced_defined = MEMBERS.shift(1, fill_value=False)
    referenced_defined.iloc[0] = MEMBERS.iloc[0]
    expected = (previous > 0.5).astype(float).where(referenced_defined & MEMBERS)
    _assert_matches(actual, expected, keys)
    assert np.isnan(actual.at[DATES[5], "B"])
    assert actual.at[DATES[0], "A"] == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_recursive_state_stays_defined_only_when_it_emits_state(backend: str) -> None:
    # C is not a member on days 4 and 5.  EMA emits its decayed state there
    # (``output=emit_state``), so those days count; RMA masks a missing input
    # (``output=mask``), so they do not.  B has no state before day 5.
    counted = {
        operator: _evaluate_keys(f"TS_SUM(IF({operator}(RANK($close), 3) > -1, 1, 0), 3)", backend)[
            0
        ]
        for operator in ("EMA", "RMA")
    }
    reentry, entry = DATES[6], DATES[5]
    assert counted["EMA"].at[reentry, "C"] == 3.0
    assert counted["RMA"].at[reentry, "C"] == 1.0
    assert counted["EMA"].at[entry, "B"] == 1.0
    # RMA needs three valid inputs before it emits.  On B's entry day its input
    # is defined, so the warm-up NaN is a defined missing value and the
    # condition is a real false, unlike the non-member days before it.
    assert counted["RMA"].at[entry, "B"] == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_history_before_the_output_start_follows_the_same_rules(backend: str) -> None:
    start = DATES[6]
    outer, outer_keys = _evaluate_keys("RANK(TS_MEAN($close, 3))", backend, start=start)
    assert outer_keys == _member_keys(MEMBERS, start)
    expected = CLOSE.rolling(3, min_periods=1).mean().where(MEMBERS).rank(axis=1, pct=True)
    _assert_matches(outer, expected, outer_keys)
    inner, inner_keys = _evaluate_keys("TS_MEAN(RANK($close), 3)", backend, start=start)
    _assert_matches(inner, _member_rank().rolling(3, min_periods=1).mean(), inner_keys)


@pytest.mark.parametrize("backend", BACKENDS)
def test_membership_masks_are_shared_and_counted(backend: str) -> None:
    specs = [
        FactorSpec(factor_id=name, factor_name=name, expression=expression)
        for name, expression in (("rank", "RANK($close)"), ("zscore", "ZSCORE($close)"))
    ]
    with universe_membership_scope(MEMBERSHIP):
        result = evaluate_factor_batch(
            specs, _run_spec(backend), qlib_evaluator=field_frame_evaluator(MARKET)
        )
    assert result.success_count == 2
    assert result.stats["definedness_mask_count"] == 1
    assert result.stats["definedness_mask_resident_bytes"] == MEMBERS.size


# --- what changes without a membership ------------------------------------------------

_ONE_DOMAIN_EXPRESSIONS = (
    "$close",
    "RANK($close)",
    "TS_MEAN(RANK($close), 3)",
    "IF($close > 10, 1, 0)",
    "DELAY($close, 2) - DELTA($close, 1)",
    "TS_CORR($close, $close * 2, 4)",
    "EMA($close, 3)",
    "RMA($close, 3)",
    "TS_ZSCORE($close, 4)",
    "TS_PCTCHANGE($close, 2)",
    "ZSCORE(TS_ARGMAX($close, 5))",
)


@pytest.mark.parametrize("backend", BACKENDS)
def test_inputs_on_one_domain_get_no_definedness_mask(backend: str) -> None:
    """Audit boundary: one observation domain and no membership change nothing.

    This is the shape of the Qlib provider path, where every field of an
    instrument comes from one request.  The binder then returns each handler's
    value untouched, so no mask is created anywhere in the batch.
    """
    specs = [
        FactorSpec(factor_id=str(index), factor_name=str(index), expression=expression)
        for index, expression in enumerate(_ONE_DOMAIN_EXPRESSIONS)
    ]
    result = evaluate_factor_batch(
        specs, _run_spec(backend), qlib_evaluator=field_frame_evaluator(MARKET)
    )
    assert result.failure_count == 0, [item.error for item in result.results]
    assert result.stats["definedness_mask_count"] == 0


def _split_domain_evaluator(missing_volume: list[tuple[pd.Timestamp, str]]):
    volume = CLOSE * 1000.0 + 1.0
    volume_long = _long(volume, "value")
    drop = set(missing_volume)
    volume_long = volume_long[
        [
            (date, name) not in drop
            for date, name in zip(volume_long.datetime, volume_long.instrument, strict=True)
        ]
    ]
    close_long = _long(CLOSE, "value")

    def evaluate(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        frame = {"$close": close_long, "$volume": volume_long}[expression.strip()]
        return frame.reset_index(drop=True)

    return evaluate


@pytest.mark.parametrize("backend", BACKENDS)
def test_outer_union_no_longer_reads_a_missing_side_as_defined(backend: str) -> None:
    """Audit: the public-path change of this contract.

    With ``$volume`` lacking B on days 3 and 4, ``outer_union`` keeps those keys
    because ``$close`` has them.  Before node definedness the volume side was a
    NaN there and a ``two_valued_false`` comparison wrote a real 0, which a
    rolling mean then averaged in.  Now the comparison is undefined there and
    the window skips it.  Arithmetic was NaN before and stays NaN.
    """
    gap = [(DATES[3], "B"), (DATES[4], "B")]
    evaluator = _split_domain_evaluator(gap)

    def run(expression: str, **policy) -> pd.DataFrame:
        run_spec = _run_spec(backend, evaluation_policy=FactorEvaluationPolicy(**policy))
        out = evaluate_factor_expression(expression, run_spec, qlib_evaluator=evaluator)
        return out.set_index(["datetime", "instrument"])["value"]

    compared = run("$close * 1000 < $volume")
    for key in gap:
        assert key in compared.index and np.isnan(compared[key])
    assert compared.drop(gap).eq(1.0).all()

    summed = run("$close + $volume")
    assert all(np.isnan(summed[key]) for key in gap)

    # Before: (0 + 0 + 1) / 3 on day 5 and (1 + 0 + 0) / 3 on day 4.
    smoothed = run("TS_MEAN(IF($close * 1000 < $volume, 1, 0), 3)")
    assert smoothed[(DATES[5], "B")] == 1.0
    assert smoothed[(DATES[4], "B")] == 1.0

    inner = run("$close * 1000 < $volume", panel_alignment="inner_intersection")
    assert not any(key in inner.index for key in gap)


# --- IF reads only the branch its condition selects ----------------------------------

_GAP = [(DATES[3], "B"), (DATES[4], "B")]


def _branch_evaluator():
    """``$volume`` lacks the gap keys; ``$flag`` is observed there but NaN."""
    volume = _split_domain_evaluator(_GAP)
    flag = _long(pd.DataFrame(1.0, index=DATES, columns=INSTRUMENTS), "value")
    flag.loc[
        [(d, n) in set(_GAP) for d, n in zip(flag.datetime, flag.instrument, strict=True)],
        "value",
    ] = np.nan

    def evaluate(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        if expression.strip() == "$flag":
            return flag.reset_index(drop=True)
        return volume(expression, run_spec)

    return evaluate


def _root_value(
    expression: str, backend: str, condition_missing: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[pd.Series, pd.Series]:
    """The root's values and definedness at the gap keys."""
    from factor_kernel.factors.expr import evaluator as evaluator_module

    captured: list[PanelValue] = []
    restrict = evaluator_module._restrict_root_to_universe

    def capture(value: PanelValue, ctx) -> PanelValue:
        captured.append(value)
        return restrict(value, ctx)

    monkeypatch.setattr(evaluator_module, "_restrict_root_to_universe", capture)
    run_spec = _run_spec(
        backend, evaluation_policy=FactorEvaluationPolicy(condition_missing=condition_missing)
    )
    evaluate_factor_expression(expression, run_spec, qlib_evaluator=_branch_evaluator())
    (value,) = captured
    domain = value.domain
    index = pd.MultiIndex.from_tuples(_GAP)
    rows = domain.instruments.get_indexer([name for _, name in _GAP])
    columns = domain.dates.get_indexer([date for date, _ in _GAP])
    return (
        pd.Series(value.values[rows, columns], index=index),
        pd.Series(value.defined[rows, columns], index=index),
    )


_CLOSE_AT_GAP = [CLOSE.at[date, name] for date, name in _GAP]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("condition_missing", ["two_valued_false", "propagate"])
@pytest.mark.parametrize(
    ("expression", "defined", "close"),
    [
        # A known condition requires only the branch it selects.
        ("IF($close < 0, $volume, $close)", True, True),
        ("IF($close > 0, $volume, $close)", False, False),
        ("IF($close > 0, $close, $volume)", True, True),
        ("IF($close < 0, $close, $volume)", False, False),
        # An undefined condition leaves the output undefined.
        ("IF($volume > 0, $close, $close)", False, False),
    ],
)
def test_if_requires_only_the_selected_branch(
    expression: str,
    defined: bool,
    close: bool,
    backend: str,
    condition_missing: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values, definedness = _root_value(expression, backend, condition_missing, monkeypatch)
    assert definedness.tolist() == [defined] * len(_GAP)
    if close:
        assert values.tolist() == _CLOSE_AT_GAP
    else:
        assert values.isna().all()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("expression", "condition_missing", "defined", "close"),
    [
        # ``two_valued_false`` reads a defined NaN condition as false.
        ("IF($flag, $volume, $close)", "two_valued_false", True, True),
        ("IF($flag, $close, $volume)", "two_valued_false", False, False),
        # ``propagate`` yields a defined NaN that requires neither branch.
        ("IF($flag, $volume, $close)", "propagate", True, False),
        ("IF($flag, $close, $volume)", "propagate", True, False),
    ],
)
def test_if_on_a_missing_condition_follows_condition_missing(
    expression: str,
    condition_missing: str,
    defined: bool,
    close: bool,
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values, definedness = _root_value(expression, backend, condition_missing, monkeypatch)
    assert definedness.tolist() == [defined] * len(_GAP)
    if close:
        assert values.tolist() == _CLOSE_AT_GAP
    else:
        assert values.isna().all()


def test_membership_fingerprint_follows_dates_instruments_and_mask() -> None:
    dates = DATES[:3]
    base = UniverseMembership(dates, ["A", "B"], [[True, False, True], [True, True, False]])
    same = UniverseMembership(
        list(dates), pd.Index(["A", "B"]), np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
    )
    assert same.fingerprint == base.fingerprint
    changed = [
        UniverseMembership(DATES[1:4], ["A", "B"], base.mask),
        UniverseMembership(dates, ["A", "C"], base.mask),
        UniverseMembership(dates, ["A", "B"], [[True, False, True], [True, True, True]]),
        # Same mask bits, another shape: the axes keep the identities apart.
        UniverseMembership(dates[:2], ["A", "B", "C"], [[True, False], [True, True], [True, True]]),
    ]
    fingerprints = {base.fingerprint, *(item.fingerprint for item in changed)}
    assert len(fingerprints) == 1 + len(changed)
