"""SPEC-0005: the operator semantic baseline, frozen as a golden file.

`docs/reference/operator_semantic_mappings.md` pins each mapping against a real external
source ("2026-08-14 CSI300: 241,909 shared keys, 0 value diff"). Those runs need
market data and an external reference, so they cannot run in CI -- nothing was
stopping the implementation drifting between reconciliations.

The baseline answers the narrower question CI *can* answer: does the
implementation still compute what it computed when the mapping was reconciled?

    reconciliation  -> "matches the external source"  (real data, manual, dated)
    golden baseline -> "has not changed since then"   (synthetic, CI, every commit)

Neither replaces the other.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from factor_kernel.factors.expr.operators import DEFAULT_OPERATOR_REGISTRY
from factor_kernel.factors.expr.source_profiles import SOURCE_PROFILES

pytestmark = pytest.mark.spec("SPEC-0005")

REPO_ROOT = Path(__file__).resolve().parents[3]
KERNEL_SRC = Path(__file__).resolve().parents[1] / "src"
BASELINE_PATH = REPO_ROOT / "packages/factor-kernel/tests/golden/operator_semantic_baseline.json"
GENERATOR = REPO_ROOT / "scripts/build_semantic_golden.py"
# The English mapping table is the one read here. The Chinese version is a
# translation: its first two columns must carry the same code row by row
# (`test_chinese_mapping_table_matches_english`), its other columns are free.
MAPPINGS_DOC = REPO_ROOT / "docs/reference/operator_semantic_mappings.md"
MAPPINGS_DOC_ZH = REPO_ROOT / "docs/reference/operator_semantic_mappings.zh-CN.md"
# The table is located by these markers, not by its translated heading.
TABLE_BEGIN = "<!-- semantic-mappings:begin -->"
TABLE_END = "<!-- semantic-mappings:end -->"


@pytest.fixture(scope="module")
def baseline() -> dict:
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def value_at(baseline: dict, expression: str, date: str, instrument: str) -> float | None:
    rows = baseline["results"][expression]
    matches = [row for row in rows if row["datetime"] == date and row["instrument"] == instrument]
    assert len(matches) == 1, f"{expression} has {len(matches)} rows for {instrument}@{date}"
    return matches[0]["value"]


def test_baseline_matches_a_fresh_run() -> None:
    """The checked-in baseline must equal what the code computes today.

    A failure here is not necessarily a bug -- it means operator semantics
    changed. If that is intended, regenerate and explain the diff in the PR.
    """
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(GENERATOR), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        # The generator imports only factor_kernel: put this checkout's kernel
        # first so a shared virtualenv's install of another checkout is not used.
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, [str(KERNEL_SRC), os.environ.get("PYTHONPATH")])
            ),
        },
    )

    assert result.returncode == 0, result.stderr or result.stdout


def mapping_rows(path: Path) -> list[tuple[str, str]]:
    """(source, target) cells of the mapping table, header and rule excluded."""
    text = path.read_text(encoding="utf-8")
    assert text.count(TABLE_BEGIN) == 1 and text.count(TABLE_END) == 1, (
        f"{path.name} must mark its mapping table with {TABLE_BEGIN} / {TABLE_END}"
    )
    table = text.split(TABLE_BEGIN)[1].split(TABLE_END)[0].strip().splitlines()
    rows = []
    for line in table[2:]:
        columns = [column.strip() for column in line.strip().strip("|").split("|")]
        rows.append((columns[0], columns[1]))
    return rows


def code_spans(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def test_every_mapped_operator_has_a_baseline(baseline: dict) -> None:
    """Adding a row to the mapping table must come with a frozen baseline.

    Without this, a new compatibility variant could be documented and shipped
    while nothing pinned its numbers.
    """
    documented: set[str] = set()
    for source, target in mapping_rows(MAPPINGS_DOC):
        # A concrete target is the implemented contract. For `same name(s)` rows
        # the source call is the target, so audit that spelling instead.
        contract_cell = source if target.startswith("same name") else target
        documented.update(re.findall(r"\b([A-Z][A-Z0-9_]{2,})\(", contract_cell))
    covered = " ".join(baseline["results"])
    missing = sorted(name for name in documented if f"{name}(" not in covered)

    assert documented, "no operator parsed from the mapping table"
    assert not missing, (
        f"mapping table documents {missing} but the golden baseline does not cover them. "
        "Add the expression to scripts/build_semantic_golden.py and regenerate."
    )


def test_chinese_mapping_table_matches_english() -> None:
    """The two tables must name the same mappings, row by row.

    The bilingual-doc guard compares headings, code blocks and links, not table
    cells, so without this a row edited in one language only would go unnoticed.
    Only the code in the first two columns is compared; prose is translated.
    """
    english = [tuple(map(code_spans, row)) for row in mapping_rows(MAPPINGS_DOC)]
    chinese = [tuple(map(code_spans, row)) for row in mapping_rows(MAPPINGS_DOC_ZH)]

    assert len(chinese) == len(english), (
        f"Chinese table has {len(chinese)} rows, English has {len(english)}"
    )
    for index, (en, zh) in enumerate(zip(english, chinese, strict=True), start=1):
        assert zh == en, f"mapping row {index} differs: English {en}, Chinese {zh}"


def parse_call(span: str) -> tuple[str, tuple[str, ...]] | None:
    """`SMA(x, n, m)` -> ("SMA", ("x", "n", "m")); None if the span is not one call."""
    match = re.fullmatch(r"([A-Z][A-Z0-9_]*)\((.*)\)", span.strip())
    if match is None:
        return None
    args, depth, current = [], 0, ""
    for char in match.group(2):
        if char == "," and depth == 0:
            args.append(current.strip())
            current = ""
            continue
        depth += {"(": 1, ")": -1}.get(char, 0)
        current += char
    if current.strip():
        args.append(current.strip())
    return match.group(1), tuple(args)


def test_every_source_profile_mapping_is_in_the_table() -> None:
    """Each profile rewrite in code must have its own row, matching exactly.

    A row documents `profile: SOURCE(args)` -> `TARGET(args)`: its source cell
    names the profile and holds exactly one call, whose name and arity match the
    mapping, and its target cell holds the target called with the same arguments
    (a profile rewrite renames the operator and keeps the arguments). Compound
    rows (`A(x) / B(x, p)`) do not count, so a row cannot vouch for a call shape
    it does not spell out. Targets still `planned` (blocked, e.g.
    `TS_QUANTILE_FULL_DOMAIN`) are not implemented and are documented in their
    own sections instead.
    """
    documented = set()
    for source, target in mapping_rows(MAPPINGS_DOC):
        spans = code_spans(source)
        calls = [call for call in map(parse_call, spans[1:]) if call is not None]
        if len(spans) != 2 or len(calls) != 1:
            continue
        (name, args), profile = calls[0], spans[0]
        targets = [call for call in map(parse_call, code_spans(target)) if call is not None]
        for target_name, target_args in targets:
            if target_args == args:
                documented.add((profile, name, len(args), target_name))

    expected = {
        (profile.name, mapping.source_operator, mapping.arity, mapping.target_operator)
        for profile in SOURCE_PROFILES.values()
        for mapping in profile.call_mappings
        if DEFAULT_OPERATOR_REGISTRY.require(mapping.target_operator).support_level != "planned"
    }
    missing = sorted(expected - documented)

    assert expected, "no source-profile mapping found"
    assert not missing, f"source-profile mappings without an exact table row: {missing}"


def test_compatibility_variants_stay_distinct_from_canonical(baseline: dict) -> None:
    """The whole reason the variants exist is that they differ.

    If a refactor quietly made a variant an alias of its canonical operator, the
    numbers would still look plausible; only a row-by-row comparison catches it.
    """
    pairs = [
        ("TS_PCTCHANGE($close, 1)", "TS_PCTCHANGE_ZERO_FILL($close, 1)"),
        ("TS_MAD($close, 3)", "TS_MAD_MEDIAN($close, 3)"),
        ("WMA($close, 3)", "WMA_EXP_DECAY_0P9($close, 3)"),
        ("WMA_EXP_DECAY($close, 3, 0.5)", "WMA_EXP_DECAY_0P9($close, 3)"),
        ("RSI($close, 3)", "RSI_EMA_SPAN($close, 3)"),
    ]
    for canonical, variant in pairs:
        left = [row["value"] for row in baseline["results"][canonical]]
        right = [row["value"] for row in baseline["results"][variant]]
        differing = sum(1 for a, b in zip(left, right, strict=True) if a != b)

        assert differing > 0, f"{variant} no longer differs from {canonical}"


def test_unsuffixed_cross_sectional_names_are_sample_variants(baseline: dict) -> None:
    """`ZSCORE`/`CS_STD` route to the sample (ddof=1) handlers by design.

    This identity is deliberate, not an accident -- pinning it means a future
    change of default would fail loudly instead of silently shifting every
    cross-sectional factor.
    """
    for unsuffixed, sample in [
        ("ZSCORE($close)", "ZSCORE_SAMPLE($close)"),
        ("CS_STD($close)", "CS_STD_SAMPLE($close)"),
    ]:
        assert baseline["results"][unsuffixed] == baseline["results"][sample]


@pytest.mark.parametrize(
    ("description", "expression", "date", "instrument", "expected"),
    [
        # 「常数截面为 0、单点截面自然为缺失」-- mapping table, CS_STD row.
        ("constant cross-section std is zero", "CS_STD($close)", "2024-01-09", "AAA", 0.0),
        (
            "single-point cross-section sample std is missing",
            "CS_STD_SAMPLE($close)",
            "2024-01-10",
            "AAA",
            None,
        ),
        # 「常数或单点截面自然为缺失」-- mapping table, ZSCORE row.
        ("constant cross-section zscore is missing", "ZSCORE($close)", "2024-01-09", "AAA", None),
        (
            "single-point cross-section zscore is missing",
            "ZSCORE($close)",
            "2024-01-10",
            "AAA",
            None,
        ),
        # 「零分母遵循 canonical 缺失/非有限值 policy」-- TS_PCTCHANGE row.
        (
            "zero denominator yields missing, not inf",
            "TS_PCTCHANGE($close, 1)",
            "2024-01-04",
            "CCC",
            None,
        ),
        # non_finite_output=coerce_to_nan: log(0) must not survive as -inf.
        ("log1p at the singularity is missing", "LOG1P($close)", "2024-01-05", "CCC", None),
        # 「按每 instrument 实际观测行的 lag」-- DELAY row. AAA has no 2024-01-04
        # observation, so the lag reaches back to 2024-01-05's value, not a hole.
        ("lag walks observed rows", "DELAY($close, 1)", "2024-01-08", "AAA", 4.0),
    ],
)
def test_documented_edge_semantics_are_pinned(
    baseline: dict,
    description: str,
    expression: str,
    date: str,
    instrument: str,
    expected: float | None,
) -> None:
    assert value_at(baseline, expression, date, instrument) == expected, description


def test_missing_values_are_null_not_zero(baseline: dict) -> None:
    """`None` and `0.0` must stay distinguishable in the serialized baseline.

    TS_PCTCHANGE_ZERO_FILL exists precisely to turn one into the other; if the
    encoding collapsed them, the baseline could not tell the two apart.
    """
    canonical = baseline["results"]["TS_PCTCHANGE($close, 1)"]
    filled = baseline["results"]["TS_PCTCHANGE_ZERO_FILL($close, 1)"]

    assert any(row["value"] is None for row in canonical)
    assert any(row["value"] == 0.0 for row in filled)


def test_zero_fill_does_not_cover_a_zero_denominator(baseline: dict) -> None:
    """The zero-fill variant fills *missing* results, not *non-finite* ones.

    CCC goes 0.0 -> 2.0 on 2024-01-04, so pct_change divides by zero and yields
    inf rather than NaN. The fill step therefore does not touch it, and the
    run-wide `non_finite_output=coerce_to_nan` policy turns it into a missing
    value afterwards.

    The mapping table's prose ("仅将缺失结果填为 0") does not spell this case
    out, so the distinction is pinned here: a zero denominator stays missing in
    both the canonical operator and its zero-fill variant.
    """
    assert value_at(baseline, "TS_PCTCHANGE($close, 1)", "2024-01-04", "CCC") is None
    assert value_at(baseline, "TS_PCTCHANGE_ZERO_FILL($close, 1)", "2024-01-04", "CCC") is None

    # A genuinely missing input, by contrast, does get filled: AAA has no
    # 2024-01-04 observation, and the following row is filled to 0.0.
    assert value_at(baseline, "TS_PCTCHANGE($close, 1)", "2024-01-05", "AAA") is None
    assert value_at(baseline, "TS_PCTCHANGE_ZERO_FILL($close, 1)", "2024-01-05", "AAA") == 0.0
