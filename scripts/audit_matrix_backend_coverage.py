#!/usr/bin/env python3
"""Audit NumPy matrix-backend coverage for a canonical factor-library JSON file.

This is a planning audit only: it parses and resolves each expression under
observed-history semantics without initializing a data provider.  Therefore,
the report measures the current execution contract and capability declarations,
not whether a factor can be computed against a particular market dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FACTOR_KERNEL_SRC = ROOT / "packages" / "factor-kernel" / "src"
if str(FACTOR_KERNEL_SRC) not in sys.path:
    sys.path.insert(0, str(FACTOR_KERNEL_SRC))

from factor_kernel.factors import FactorRunSpec, build_execution_plan  # noqa: E402
from factor_kernel.factors.expr.capabilities import numeric_backend_capability_for  # noqa: E402
from factor_kernel.factors.expr.execution_plan import ExecutionPlanNode  # noqa: E402
from factor_kernel.semantics import CANONICAL_DAILY_V1  # noqa: E402


def main() -> None:
    args = _parse_args()
    factors = _load_factors(args.factor_library)
    run_spec = FactorRunSpec(
        provider_uri="coverage-audit://no-provider",
        market=args.market,
        start_time=args.start_time,
        end_time=args.end_time,
        freq=args.freq,
        evaluation_policy=CANONICAL_DAILY_V1,
        history_policy="instrument_observation_continuity",
        history_start_time=args.history_start_time,
        execution_backend="numpy",
    )
    results = [_audit_factor(item, run_spec) for item in factors]
    report = _build_report(args.factor_library, run_spec, results)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is None:
        print(encoded)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(encoded + "\n", encoding="utf-8")
    print(args.out)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor-library", required=True, type=Path)
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--start-time", default="2022-01-01")
    parser.add_argument("--end-time", default="2025-12-31")
    parser.add_argument("--history-start-time", default="2016-01-01")
    parser.add_argument("--freq", default="day")
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def _load_factors(path: Path) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_factors = payload.get("factors", payload)
    entries: Iterable[Any] = raw_factors.values() if isinstance(raw_factors, dict) else raw_factors
    if not isinstance(entries, Iterable):
        raise ValueError("Factor library must contain an iterable 'factors' collection.")
    factors: list[dict[str, str]] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Factor entry {index} must be an object.")
        expression = str(entry.get("factor_expression") or entry.get("expression") or "").strip()
        if not expression:
            raise ValueError(f"Factor entry {index} has no expression.")
        factors.append(
            {
                "factor_id": str(entry.get("factor_id") or index),
                "factor_name": str(entry.get("factor_name") or entry.get("name") or index),
                "expression": expression,
            }
        )
    return factors


def _audit_factor(factor: dict[str, str], run_spec: FactorRunSpec) -> dict[str, Any]:
    try:
        plan = build_execution_plan(factor["expression"]).resolve(run_spec)
    except (TypeError, ValueError) as exc:
        return {
            **factor,
            "audit_status": "parse_or_resolution_error",
            "error": str(exc),
            "operator_call_sites": [],
            "missing_numpy_call_sites": [],
        }

    call_sites = _local_call_sites(plan.root)
    missing = [site for site in call_sites if not site["numpy_capable"]]
    if plan.runtime_status != "ready" or plan.numeric_backend_status != "ready":
        audit_status = "blocked"
    elif plan.root.numeric_backend == "numpy":
        audit_status = "fully_numpy_routable"
    elif plan.root.numeric_backend == "pandas":
        audit_status = "pandas_fallback"
    else:
        audit_status = "unexpected_backend"
    return {
        **factor,
        "audit_status": audit_status,
        "plan_status": plan.status,
        "plan_evaluation_status": plan.evaluation_status,
        "runtime_status": plan.runtime_status,
        "root_runtime_route": plan.root.runtime_route,
        "root_numeric_backend": plan.root.numeric_backend,
        "root_numeric_backend_reason_code": plan.root.numeric_backend_reason_code,
        "operator_call_sites": call_sites,
        "missing_numpy_call_sites": missing,
    }


def _local_call_sites(root: ExecutionPlanNode) -> list[dict[str, str | bool]]:
    sites: list[dict[str, str | bool]] = []

    def visit(node: ExecutionPlanNode) -> None:
        if node.runtime_route == "frame" and node.node_kind == "call":
            operator = node.operator or "<unknown>"
            sites.append(
                {
                    "operator": operator,
                    "expression": node.raw_expression,
                    "numpy_capable": numeric_backend_capability_for(
                        "numpy", node.node_kind, node.operator, len(node.children)
                    )
                    is not None,
                }
            )
        for child in node.children:
            visit(child)

    visit(root)
    return sites


def _build_report(
    source: Path,
    run_spec: FactorRunSpec,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    call_sites = [site for result in results for site in result["operator_call_sites"]]
    missing = [site for result in results for site in result["missing_numpy_call_sites"]]
    return {
        "audit_version": "matrix_backend_coverage_v1",
        "source": {
            "path": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        "run_spec": run_spec.to_dict(),
        "counts": {
            "factors": len(results),
            "audit_status": dict(
                sorted(Counter(result["audit_status"] for result in results).items())
            ),
            "operator_call_sites": len(call_sites),
            "numpy_capable_call_sites": sum(site["numpy_capable"] for site in call_sites),
            "missing_numpy_call_sites": len(missing),
            "operator_call_sites_by_operator": dict(
                sorted(Counter(str(site["operator"]) for site in call_sites).items())
            ),
            "missing_numpy_call_sites_by_operator": dict(
                sorted(Counter(str(site["operator"]) for site in missing).items())
            ),
            "first_missing_numpy_operator_by_factor": dict(
                sorted(
                    Counter(
                        str(result["missing_numpy_call_sites"][0]["operator"])
                        for result in results
                        if result["missing_numpy_call_sites"]
                    ).items()
                )
            ),
        },
        "results": results,
    }


if __name__ == "__main__":
    main()
