"""WorldQuant 101 Formulaic Alphas: parse DolphinDB wq101alpha module into factor definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .dolphindb_factor_parse import parse_alpha_comment_blocks

WQ101_FACTOR_SET = "wq101"
WQ101_EXPECTED_COUNT = 101

WQ101_INDUSTRY_ALPHAS = frozenset(
    {48, 56, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100}
)

_DEFAULT_SOURCE_RELATIVE = Path("factor_sources/wq101alpha.dos")
# Pinned to the upstream commit the bundled source was copied from; upstream later
# moved the module under ``wq101alpha/1.0.0/``. See factor_sources/THIRD_PARTY_NOTICES.md.
_DDB_MODULE_URL = (
    "https://raw.githubusercontent.com/dolphindb/DolphinDBModules/"
    "43ace2cc4b81d048864ec2e40c25728d5d464e05/wq101alpha/src/wq101alpha.dos"
)
_PAPER_URL = "https://arxiv.org/pdf/1601.00991.pdf"
_TUTORIAL_URL = "https://docs.dolphindb.com/en/Tutorials/wq101alpha.html"


def default_wq101_source_path() -> Path:
    """Return bundled wq101alpha.dos path shipped with factor-kernel."""
    pkg_root = Path(__file__).resolve().parent
    return pkg_root / _DEFAULT_SOURCE_RELATIVE


def extract_wq101_factor_definitions(
    source_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse DolphinDB wq101alpha.dos into standardized factor-library records."""
    path = Path(source_path) if source_path is not None else default_wq101_source_path()
    if not path.is_file():
        raise FileNotFoundError(f"wq101alpha source file not found: {path}")

    text = path.read_text(encoding="utf-8")
    parsed = _parse_wq101alpha_dos(text)
    if len(parsed) != WQ101_EXPECTED_COUNT:
        missing = sorted(
            set(range(1, WQ101_EXPECTED_COUNT + 1)) - {item["index"] for item in parsed}
        )
        raise ValueError(
            f"Expected {WQ101_EXPECTED_COUNT} WQ101 factors, parsed {len(parsed)}. "
            f"Missing alpha indices: {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )

    parsed.sort(key=lambda item: int(item["index"]))
    factors: list[dict[str, Any]] = []
    for item in parsed:
        index = int(item["index"])
        params = list(item["parameters"])
        factors.append(
            {
                "factor_id": f"wq101_{index:03d}",
                "wq_name": item["wq_name"],
                "index": index,
                "paper_formula": item["paper_formula"],
                "expression_lang": "dolphindb",
                "expression": item["dolphindb_definition"],
                "dolphindb_body": item["dolphindb_body"],
                "parameters": params,
                "requires_industry": index in WQ101_INDUSTRY_ALPHAS or "indclass" in params,
                "requires_cap": "cap" in params,
            }
        )

    meta = {
        "source": "worldquant",
        "factor_set": WQ101_FACTOR_SET,
        "num_factors": len(factors),
        "expression_lang": "dolphindb",
        "module_name": "wq101alpha",
        "fractional_window_policy": "nearest_integer_half_up",
        "source_file": str(path.resolve()),
        "upstream": {
            "paper": _PAPER_URL,
            "dolphindb_module_url": _DDB_MODULE_URL,
            "dolphindb_tutorial_url": _TUTORIAL_URL,
        },
        "industry_alpha_indices": sorted(WQ101_INDUSTRY_ALPHAS),
        "panel_compute": {
            "supported": True,
            "coverage": "per_factor",
            "engine": "factor_kernel_hybrid_evaluator",
            "entrypoint": "factor_kernel.data.factor_panel.compute_canonical_factor_panel",
            "status_field": "execution_status",
            "note": (
                "WQAlpha1..101 formulas are normalized to canonical expressions at sync time and "
                "evaluated by the factor-kernel hybrid evaluator (evaluate_factor_batch), "
                "not qlib D.features. Each factor's execution_status says whether it is "
                "ready or blocked (missing industry/market-cap data or unimplemented source "
                "operators); blocked factors are skipped and reported, never approximated."
            ),
        },
    }
    return factors, meta


def _parse_wq101alpha_dos(text: str) -> list[dict[str, Any]]:
    blocks, missing_impl = parse_alpha_comment_blocks(
        text,
        function_name_pattern=r"WQAlpha\d+",
    )
    if missing_impl:
        raise ValueError(f"WQ101 source has unimplemented alpha indices: {missing_impl[:10]}")

    parsed: list[dict[str, Any]] = []
    for item in blocks:
        index = int(item["index"])
        wq_name = str(item["func_name"] or f"WQAlpha{index}")
        params = list(item["parameters"])
        body = str(item["dolphindb_body"] or "").strip()
        params_sig = ", ".join(params)
        parsed.append(
            {
                "index": index,
                "paper_formula": item["paper_formula"],
                "wq_name": wq_name,
                "parameters": params,
                "dolphindb_body": body,
                "dolphindb_definition": f"def {wq_name}({params_sig}){{\n{body}\n}}",
            }
        )
    return parsed
