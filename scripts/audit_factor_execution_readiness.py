#!/usr/bin/env python3
"""Run a bounded real-Qlib readiness audit for a factor-library JSON file.

The audit deliberately separates planner readiness from successful execution
against one concrete Qlib/backend profile.  It is intended for capability
validation, not numerical reconciliation: use AlphaLoop's reconciliation
harness for pointwise value comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FACTOR_KERNEL_SRC = ROOT / "packages" / "factor-kernel" / "src"
if str(FACTOR_KERNEL_SRC) not in sys.path:
    sys.path.insert(0, str(FACTOR_KERNEL_SRC))

from factor_kernel.data.qlib import _flatten_columns, _normalize_index  # noqa: E402
from factor_kernel.factors import (  # noqa: E402
    FactorRunSpec,
    FactorSpec,
    build_execution_plan,
    evaluate_factor,
)
from factor_kernel.factors.expr.translator import translate_to_qlib_expression  # noqa: E402
from factor_kernel.semantics import (  # noqa: E402
    CANONICAL_DAILY_V1,
    STRICT_WINDOW_DAILY_V1,
)


def main() -> None:
    args = _parse_args()
    factors = _load_factors(args.factor_library)
    run_spec = _build_run_spec(args)
    selected = _select_factors(factors, route=args.route, limit=args.limit)
    _initialize_qlib(args.provider_uri, kernels=args.kernels)

    # ``evaluate_factor`` delegates Qlib leaves through this module-level
    # initializer.  Qlib is already initialized above with an explicit worker
    # bound, so retain that session for all expressions in this audit.
    import factor_kernel.factors.expr.evaluator as evaluator

    evaluator.init_qlib = lambda provider_uri, region="cn": None
    results = [_audit_one(item, run_spec, instrument=args.instrument) for item in selected]
    report = {
        "audit_version": "factor_execution_readiness_v1",
        "backend_profile": {"qlib_version": _qlib_version(), "kernels": args.kernels},
        "run_spec": run_spec.to_dict(),
        "selection": {
            "route": args.route,
            "limit": args.limit,
            "instrument": args.instrument,
        },
        "counts": {
            "selected": len(results),
            "plan_status": dict(sorted(Counter(item["plan_status"] for item in results).items())),
            "plan_evaluation_status": dict(
                sorted(Counter(item["plan_evaluation_status"] for item in results).items())
            ),
            "resolved_runtime_status": dict(
                sorted(Counter(item["resolved_runtime_status"] for item in results).items())
            ),
            "resolved_root_route": dict(
                sorted(Counter(item["resolved_root_route"] for item in results).items())
            ),
            "runtime_status": dict(
                sorted(Counter(item["runtime_status"] for item in results).items())
            ),
            "route_audit_status": dict(
                sorted(Counter(item["route_audit_status"] for item in results).items())
            ),
        },
        "results": results,
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is None:
        print(encoded)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
        print(args.out)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor-library", type=Path, required=True)
    parser.add_argument("--provider-uri", required=True)
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--end-time", required=True)
    parser.add_argument("--freq", default="day")
    parser.add_argument("--region", default="cn")
    parser.add_argument(
        "--evaluation-policy",
        choices=("canonical_daily_v1", "strict_window_daily_v1"),
        default="canonical_daily_v1",
    )
    parser.add_argument(
        "--history-policy",
        choices=("provider_extended_window", "instrument_observation_continuity"),
        default="provider_extended_window",
    )
    parser.add_argument("--history-start-time")
    parser.add_argument("--kernels", type=int, default=1)
    parser.add_argument("--route", choices=("all", "direct", "hybrid"), default="all")
    parser.add_argument(
        "--instrument",
        help="Use one real instrument for direct-Qlib parser/execution audits. "
        "Do not use this mode to validate cross-sectional hybrid semantics.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def _build_run_spec(args: argparse.Namespace) -> FactorRunSpec:
    if args.history_policy == "instrument_observation_continuity" and not args.history_start_time:
        raise ValueError("--history-start-time is required with instrument_observation_continuity.")
    policy = (
        CANONICAL_DAILY_V1
        if args.evaluation_policy == "canonical_daily_v1"
        else STRICT_WINDOW_DAILY_V1
    )
    return FactorRunSpec(
        provider_uri=args.provider_uri,
        market=args.market,
        start_time=args.start_time,
        end_time=args.end_time,
        freq=args.freq,
        region=args.region,
        evaluation_policy=policy,
        history_policy=args.history_policy,
        history_start_time=args.history_start_time,
    )


def _load_factors(path: Path) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_factors = payload.get("factors", payload)
    if isinstance(raw_factors, dict):
        raw_factors = raw_factors.values()
    if not isinstance(raw_factors, list) and not hasattr(raw_factors, "__iter__"):
        raise ValueError("Factor library must contain an iterable 'factors' collection.")
    factors: list[dict[str, str]] = []
    for index, raw in enumerate(raw_factors, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"Factor entry {index} must be an object.")
        expression = str(raw.get("factor_expression") or raw.get("expression") or "").strip()
        if not expression:
            raise ValueError(f"Factor entry {index} has no expression.")
        factors.append(
            {
                "factor_id": str(raw.get("factor_id") or index),
                "factor_name": str(raw.get("factor_name") or raw.get("name") or index),
                "expression": expression,
            }
        )
    return factors


def _select_factors(
    factors: list[dict[str, str]], *, route: str, limit: int | None
) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    for item in factors:
        plan = build_execution_plan(item["expression"])
        if plan.evaluation_status != "ready":
            continue
        if route == "direct" and plan.status != "supported":
            continue
        if route == "hybrid" and plan.status != "hybrid":
            continue
        selected.append(item)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def _initialize_qlib(provider_uri: str, *, kernels: int) -> None:
    import qlib
    from qlib.constant import REG_CN

    if kernels <= 0:
        raise ValueError("--kernels must be positive.")
    qlib.init(provider_uri=provider_uri, region=REG_CN, kernels=kernels)


def _qlib_version() -> str:
    import qlib

    return str(getattr(qlib, "__version__", "unknown"))


def _recording_qlib_evaluator(calls: list[str], instrument: str | None):
    """Return a real Qlib backend while retaining every delegated expression."""
    from qlib.data import D

    def evaluate(expression: str, run_spec: FactorRunSpec):
        calls.append(expression)
        instruments = [instrument] if instrument else D.instruments(market=run_spec.market)
        frame = D.features(
            instruments=instruments,
            fields=[expression],
            start_time=run_spec.start_time,
            end_time=run_spec.end_time,
            freq=run_spec.freq,
        )
        frame = _flatten_columns(_normalize_index(frame))
        value_columns = [
            column for column in frame.columns if column not in {"datetime", "instrument"}
        ]
        if len(value_columns) != 1:
            raise ValueError(f"Expected one Qlib value column, got {value_columns!r}.")
        return frame[["datetime", "instrument", value_columns[0]]].rename(
            columns={value_columns[0]: "value"}
        )

    return evaluate


def _audit_one(
    item: dict[str, str], run_spec: FactorRunSpec, *, instrument: str | None
) -> dict[str, Any]:
    plan = build_execution_plan(item["expression"])
    resolved_plan = plan.resolve(run_spec)
    qlib_calls: list[str] = []
    result = evaluate_factor(
        FactorSpec(item["factor_id"], item["factor_name"], item["expression"]),
        run_spec,
        qlib_evaluator=_recording_qlib_evaluator(qlib_calls, instrument),
    )
    planned_qlib_boundaries = _planned_qlib_boundaries(resolved_plan.root)
    route_audit_status, route_audit_error = _audit_runtime_route(
        resolved_plan,
        result.status,
        qlib_calls,
        planned_qlib_boundaries,
    )
    return {
        "factor_id": item["factor_id"],
        "factor_name": item["factor_name"],
        "expression": item["expression"],
        "plan_status": plan.status,
        "plan_evaluation_status": plan.evaluation_status,
        "plan_evaluation_reason_code": plan.evaluation_reason_code,
        "resolved_runtime_status": resolved_plan.runtime_status,
        "resolved_runtime_reason_code": resolved_plan.runtime_reason_code,
        "resolved_runtime_reason_detail": resolved_plan.runtime_reason_detail,
        "resolved_root_route": resolved_plan.root.runtime_route,
        "resolved_plan": resolved_plan.to_dict(),
        "runtime_status": result.status,
        "runtime_error": result.error,
        "num_rows": result.stats.get("num_rows") if result.stats else None,
        "runtime_trace": {
            "planned_qlib_boundaries": planned_qlib_boundaries,
            "observed_qlib_calls": qlib_calls,
        },
        "route_audit_status": route_audit_status,
        "route_audit_error": route_audit_error,
    }


def _planned_qlib_boundaries(node: Any, parent_route: str | None = None) -> list[str]:
    """List Qlib expressions allowed to cross from resolved frame execution."""
    route = getattr(node, "runtime_route", None)
    if route == "blocked":
        return []
    if route == "qlib" and parent_route != "qlib":
        if getattr(node, "node_kind", None) == "literal":
            return []
        expression = str(node.raw_expression)
        return [translate_to_qlib_expression(expression)]
    boundaries: list[str] = []
    for child in getattr(node, "children", ()):
        boundaries.extend(_planned_qlib_boundaries(child, route))
    return boundaries


def _audit_runtime_route(
    resolved_plan: Any,
    runtime_status: str,
    observed_qlib_calls: list[str],
    planned_qlib_boundaries: list[str],
) -> tuple[str, str | None]:
    """Reject runtime paths that the resolved plan did not authorize."""
    if resolved_plan.runtime_status == "blocked":
        if observed_qlib_calls:
            return "mismatch", "resolved_blocked_but_qlib_was_called"
        if runtime_status == "success":
            return "mismatch", "resolved_blocked_but_runtime_succeeded"
        return "ok", None
    unexpected = [call for call in observed_qlib_calls if call not in planned_qlib_boundaries]
    if unexpected:
        return "mismatch", "unexpected_qlib_delegate: " + ", ".join(unexpected)
    if runtime_status != "success":
        return "runtime_error", "resolved_ready_but_runtime_failed"
    return "ok", None


if __name__ == "__main__":
    main()
