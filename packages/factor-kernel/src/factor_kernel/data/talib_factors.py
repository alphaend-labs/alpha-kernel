"""TA-Lib technical indicator library definitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TALIB_FACTOR_SET = "talib"

_DEFAULT_MANIFEST_RELATIVE = Path("factor_sources/talib_functions.json")
_TALIB_HOME_URL = "https://ta-lib.org/"
_TALIB_FUNCTIONS_URL = "https://ta-lib.org/functions/"
_TALIB_PYTHON_URL = "https://ta-lib.github.io/ta-lib-python/"


def default_talib_manifest_path() -> Path:
    """Return bundled TA-Lib manifest path shipped with factor-kernel."""
    pkg_root = Path(__file__).resolve().parent
    return pkg_root / _DEFAULT_MANIFEST_RELATIVE


def extract_talib_factor_definitions(
    manifest_path: str | Path | None = None,
    *,
    prefer_live_metadata: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load TA-Lib indicator definitions from live metadata or bundled manifest."""
    if prefer_live_metadata:
        try:
            return _extract_from_live_talib()
        except ImportError:
            pass

    path = Path(manifest_path) if manifest_path is not None else default_talib_manifest_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"TA-Lib manifest not found: {path}. Install ta-lib or provide talib_functions.json."
        )
    return _load_manifest(path)


def _extract_from_live_talib() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import talib
    from talib import abstract, get_function_groups, get_functions

    records: list[dict[str, Any]] = []
    index = 0
    for name in sorted(get_functions()):
        info = abstract.Function(name).info
        outputs = list(info.get("output_names") or ["real"])
        params = _serialize_mapping(info.get("parameters") or {})
        inputs = _serialize_mapping(info.get("input_names") or {})
        flags = list(info.get("function_flags") or [])
        display_name = str(info.get("display_name", name))
        group = str(info.get("group", "Unknown"))
        for output_name in outputs:
            index += 1
            records.append(
                _build_factor_record(
                    index=index,
                    talib_name=name,
                    output_name=str(output_name),
                    display_name=display_name,
                    group=group,
                    input_names=inputs,
                    parameters=params,
                    function_flags=flags,
                )
            )

    meta = {
        "source": "talib",
        "factor_set": TALIB_FACTOR_SET,
        "num_factors": len(records),
        "num_functions": len(get_functions()),
        "expression_lang": "talib",
        "library_name": "TA-Lib",
        "talib_version": getattr(talib, "__version__", "unknown"),
        "source_file": "live:talib.abstract",
        "upstream": {
            "home_url": _TALIB_HOME_URL,
            "functions_url": _TALIB_FUNCTIONS_URL,
            "python_url": _TALIB_PYTHON_URL,
        },
        "function_groups": {k: list(v) for k, v in get_function_groups().items()},
        "panel_compute": {
            "supported": False,
            "engine": "talib",
            "note": (
                "Factor values are computed via TA-Lib Python abstract API. "
                "Unified Qlib panel builder does not execute TA-Lib yet."
            ),
        },
    }
    return records, meta


def _load_manifest(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_records = payload.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError(f"Invalid TA-Lib manifest: {path}")

    factors: list[dict[str, Any]] = []
    for raw in raw_records:
        index = int(raw["index"])
        talib_name = str(raw["talib_name"])
        output_name = str(raw.get("output_name", "real"))
        factors.append(
            _build_factor_record(
                index=index,
                talib_name=talib_name,
                output_name=output_name,
                display_name=str(raw.get("display_name", talib_name)),
                group=str(raw.get("group", "Unknown")),
                input_names=dict(raw.get("input_names") or {}),
                parameters=dict(raw.get("parameters") or {}),
                function_flags=list(raw.get("function_flags") or []),
                paper_formula_url=str(raw.get("paper_formula_url", _function_doc_url(talib_name))),
            )
        )

    meta = {
        "source": "talib",
        "factor_set": TALIB_FACTOR_SET,
        "num_factors": len(factors),
        "num_functions": int(payload.get("num_functions", 0)) or None,
        "expression_lang": "talib",
        "library_name": "TA-Lib",
        "talib_version": payload.get("talib_version"),
        "source_file": str(path.resolve()),
        "upstream": {
            "home_url": _TALIB_HOME_URL,
            "functions_url": _TALIB_FUNCTIONS_URL,
            "python_url": _TALIB_PYTHON_URL,
        },
        "function_groups": payload.get("function_groups"),
        "panel_compute": {
            "supported": False,
            "engine": "talib",
            "note": (
                "Factor values are computed via TA-Lib Python abstract API. "
                "Unified Qlib panel builder does not execute TA-Lib yet."
            ),
        },
    }
    return factors, meta


def _build_factor_record(
    *,
    index: int,
    talib_name: str,
    output_name: str,
    display_name: str,
    group: str,
    input_names: dict[str, Any],
    parameters: dict[str, Any],
    function_flags: list[str],
    paper_formula_url: str | None = None,
) -> dict[str, Any]:
    return {
        "factor_id": f"talib_{index:03d}",
        "talib_name": talib_name,
        "output_name": output_name,
        "index": index,
        "display_name": display_name,
        "group": group,
        "paper_formula_url": paper_formula_url or _function_doc_url(talib_name),
        "expression_lang": "talib",
        "expression": f"talib.{talib_name}(..., output='{output_name}')",
        "input_names": input_names,
        "parameters": parameters,
        "default_parameters": dict(parameters),
        "function_flags": function_flags,
        "implemented": True,
    }


def _function_doc_url(talib_name: str) -> str:
    return f"{_TALIB_FUNCTIONS_URL}{talib_name}.html"


def _serialize_mapping(value: Any) -> Any:
    if hasattr(value, "items"):
        return {str(k): _serialize_mapping(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_mapping(v) for v in value]
    return value
