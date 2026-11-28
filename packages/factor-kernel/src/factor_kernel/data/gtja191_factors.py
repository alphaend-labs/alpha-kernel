"""Guotai Junan (GTJA) 191 Alpha factor library definitions."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .dolphindb_factor_parse import parse_alpha_comment_blocks

GTJA191_FACTOR_SET = "gtja191"
GTJA191_EXPECTED_COUNT = 191

_INDEX_FIELD_ALPHAS = frozenset({30, 75, 149, 181, 182})

_DEFAULT_SOURCE_RELATIVE = Path("factor_sources/gtja191Alpha.dos")
# Pinned to the upstream commit the bundled sources were copied from; upstream
# later moved the module under ``gtja191Alpha/1.0.0/`` and the ``master`` paths 404.
# See factor_sources/THIRD_PARTY_NOTICES.md.
_DDB_COMMIT = "43ace2cc4b81d048864ec2e40c25728d5d464e05"
_DDB_MODULE_URL = (
    f"https://raw.githubusercontent.com/dolphindb/DolphinDBModules/{_DDB_COMMIT}/"
    "gtja191Alpha/src/gtja191Alpha.dos"
)
_DDB_REPO_URL = f"https://github.com/dolphindb/DolphinDBModules/tree/{_DDB_COMMIT}/gtja191Alpha"
_DDB_README_URL = (
    f"https://raw.githubusercontent.com/dolphindb/DolphinDBModules/{_DDB_COMMIT}/"
    "gtja191Alpha/README_CN.md"
)

# A small number of paper-formula comments in the upstream module contain
# transcription errors. The source basis is recorded per override below; the
# original paper formula and function body remain preserved in the factor record.
_NORMALIZATION_FORMULA_BASIS: dict[int, str] = {
    10: "faithful_to_dolphindb_body",
    23: "faithful_to_dolphindb_body",
    54: "faithful_to_dolphindb_body",
    127: "paper_intent_corrects_dolphindb_body",
    166: "faithful_to_dolphindb_body",
    180: "faithful_to_dolphindb_body",
    # The paper's denominator SUM(...) has no window; the DolphinDB body uses 20.
    181: "faithful_to_dolphindb_body",
    190: "paper_intent_corrects_dolphindb_body",
}
_NORMALIZATION_FORMULA_OVERRIDES: dict[int, str] = {
    10: ("RANK(MAX(POW((RETURNS(CLOSE)<0?STD(RETURNS(CLOSE),20):CLOSE),2),5))"),
    23: (
        "SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)/"
        "(SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)+"
        "SMA((CLOSE<=DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1))*100"
    ),
    54: "-RANK(TS_STD(ABS(CLOSE-OPEN),10)+(CLOSE-OPEN)+CORR(CLOSE,OPEN,10))",
    127: ("POW(MEAN(POW(100*(CLOSE-MAX(CLOSE,12))/MAX(CLOSE,12),2),12),0.5)"),
    166: (
        "-20*POW(20-1,1.5)*SUM(CLOSE/DELAY(CLOSE,1)-1-"
        "MEAN(CLOSE/DELAY(CLOSE,1)-1,20),20)/"
        "((20-1)*(20-2)*POW(SUM(POW(MEAN(CLOSE/DELAY(CLOSE,1),20),2),20),1.5))"
    ),
    180: (
        "IF(MEAN(VOLUME,20)<VOLUME,-TSRANK(ABS(DELTA(CLOSE,7)),60)*SIGN(DELTA(CLOSE,7)),-VOLUME)"
    ),
    181: (
        "SUM(((CLOSE/DELAY(CLOSE,1)-1)-MEAN((CLOSE/DELAY(CLOSE,1)-1),20))-"
        "POW(BANCHMARKINDEXCLOSE-MEAN(BANCHMARKINDEXCLOSE,20),2),20)/"
        "SUM(POW(BANCHMARKINDEXCLOSE-MEAN(BANCHMARKINDEXCLOSE,20),3),20)"
    ),
    190: (
        "LOG(((COUNT(CLOSE/DELAY(CLOSE,1)-1>"
        "POW(CLOSE/DELAY(CLOSE,19),1/20)-1,20)-1)*"
        "SUMIF(POW(CLOSE/DELAY(CLOSE,1)-1-"
        "(POW(CLOSE/DELAY(CLOSE,19),1/20)-1),2),20,"
        "CLOSE/DELAY(CLOSE,1)-1<POW(CLOSE/DELAY(CLOSE,19),1/20)-1))/"
        "(COUNT(CLOSE/DELAY(CLOSE,1)-1<"
        "POW(CLOSE/DELAY(CLOSE,19),1/20)-1,20)*"
        "SUMIF(POW(CLOSE/DELAY(CLOSE,1)-1-"
        "(POW(CLOSE/DELAY(CLOSE,19),1/20)-1),2),20,"
        "CLOSE/DELAY(CLOSE,1)-1>POW(CLOSE/DELAY(CLOSE,19),1/20)-1)))"
    ),
}


def default_gtja191_source_path() -> Path:
    """Return bundled gtja191Alpha.dos path shipped with factor-kernel."""
    pkg_root = Path(__file__).resolve().parent
    return pkg_root / _DEFAULT_SOURCE_RELATIVE


def extract_gtja191_factor_definitions(
    source_path: str | Path | None = None,
    *,
    prepare_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse DolphinDB gtja191Alpha.dos into standardized factor-library records."""
    path = Path(source_path) if source_path is not None else default_gtja191_source_path()
    if not path.is_file():
        raise FileNotFoundError(f"gtja191Alpha source file not found: {path}")

    text = path.read_text(encoding="utf-8")
    parsed, missing_impl = parse_alpha_comment_blocks(
        text,
        function_name_pattern=r"gtjaAlpha\d+",
    )
    prepare_params = _load_prepare_parameter_map(prepare_path)

    if len(parsed) != GTJA191_EXPECTED_COUNT:
        missing = sorted(
            {idx for idx in range(1, GTJA191_EXPECTED_COUNT + 1)}
            - {item["index"] for item in parsed}
        )
        raise ValueError(
            f"Expected {GTJA191_EXPECTED_COUNT} GTJA191 factors, parsed {len(parsed)}. "
            f"Missing alpha indices: {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )

    parsed.sort(key=lambda item: int(item["index"]))
    factors: list[dict[str, Any]] = []
    for item in parsed:
        index = int(item["index"])
        func_name = item["func_name"] or f"gtjaAlpha{index}"
        params = list(item["parameters"]) or prepare_params.get(index, [])
        if not params and item["implemented"]:
            raise ValueError(
                f"GTJA alpha {index} is implemented but parameters could not be resolved."
            )

        body = item["dolphindb_body"]
        params_sig = ", ".join(params)
        expression = None
        if item["implemented"] and body is not None:
            expression = f"def {func_name}({params_sig}){{\n{body}\n}}"

        factors.append(
            {
                "factor_id": f"gtja191_{index:03d}",
                "gtja_name": func_name,
                "index": index,
                "paper_formula": item["paper_formula"],
                "normalization_formula": _NORMALIZATION_FORMULA_OVERRIDES.get(index),
                "normalization_formula_basis": _NORMALIZATION_FORMULA_BASIS.get(index),
                "expression_lang": "dolphindb",
                "expression": expression,
                "dolphindb_body": body,
                "parameters": params,
                "requires_index": index in _INDEX_FIELD_ALPHAS
                or bool({"index_open", "index_close"} & set(params)),
                "implemented": bool(item["implemented"]),
            }
        )

    unimplemented = sorted(item["index"] for item in factors if not item["implemented"])
    meta = {
        "source": "gtja",
        "factor_set": GTJA191_FACTOR_SET,
        "num_factors": len(factors),
        "num_implemented": sum(1 for item in factors if item["implemented"]),
        "expression_lang": "dolphindb",
        "module_name": "gtja191Alpha",
        "source_file": str(path.resolve()),
        "upstream": {
            "provider": "Guotai Junan Securities",
            "report": "基于短周期价量特征的多因子选股体系——数量化专题之九十三 (2017-06)",
            "dolphindb_module_url": _DDB_MODULE_URL,
            "dolphindb_repo_url": _DDB_REPO_URL,
            "dolphindb_readme_url": _DDB_README_URL,
        },
        "index_alpha_indices": sorted(_INDEX_FIELD_ALPHAS),
        "unimplemented_alpha_indices": unimplemented,
        "panel_compute": {
            "supported": True,
            "coverage": "per_factor",
            "engine": "factor_kernel_hybrid_evaluator",
            "entrypoint": "factor_kernel.data.factor_panel.compute_canonical_factor_panel",
            "status_field": "execution_status",
            "note": (
                "gtjaAlpha1..191 formulas are normalized to canonical expressions at sync time and "
                "evaluated by the factor-kernel hybrid evaluator (evaluate_factor_batch), "
                "not qlib D.features. Each factor's execution_status says whether it is "
                "ready or blocked (missing industry/market-cap data or unimplemented source "
                "operators); blocked factors are skipped and reported, never approximated."
            ),
        },
    }
    return factors, meta


def _load_prepare_parameter_map(prepare_path: str | Path | None) -> dict[int, list[str]]:
    """Parse gtja191Prepare.dos calAlpha calls to recover parameter lists."""
    if prepare_path is None:
        pkg_root = Path(__file__).resolve().parent
        path = pkg_root / "factor_sources/gtja191Prepare.dos"
    else:
        path = Path(prepare_path)
    if not path.is_file():
        return {}

    text = path.read_text(encoding="utf-8")
    mapping: dict[int, list[str]] = {}
    pattern = re.compile(
        r"def\s+gtjaCalAlpha(?P<index>\d+)\([^{]+\{[^}]*gtja191Alpha::gtjaAlpha\d+\((?P<args>[^)]*)\)",
        re.DOTALL,
    )
    for match in pattern.finditer(text):
        index = int(match.group("index"))
        args = [
            part.strip().removeprefix("input.")
            for part in match.group("args").split(",")
            if part.strip()
        ]
        mapping[index] = args
    return mapping
