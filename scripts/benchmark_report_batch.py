"""Compare independent reads, fused reads and shared computation on public CSI300 data."""

from __future__ import annotations

import gc
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import factor_kernel.api as fk
from factor_kernel.factors.expr.evaluator import (
    _BatchEvaluationState,
    _build_batch_execution_graph,
    _collect_batch_provider_requests,
    _evaluate_prepared_factor,
    _prefetch_provider_requests,
    _prepare_factor_evaluation,
)
from factor_kernel.factors.expr.execution_plan import build_execution_plan
from factor_kernel.factors.external_fields import ExternalFieldSet, is_external_field


def compare_panels(res_a, res_b) -> dict[str, Any]:
    map_a = {r.spec.factor_id: r for r in res_a if r.status == "success"}
    map_b = {r.spec.factor_id: r for r in res_b if r.status == "success"}
    common = sorted(set(map_a) & set(map_b))
    if not common or len(common) != len(res_a) or len(common) != len(res_b):
        raise ValueError("Missing, duplicate or unsuccessful factors")
    max_abs = 0.0
    nan_mismatches = 0
    for fid in common:
        pa = map_a[fid].panel.sort_values(["datetime", "instrument"])
        pb = map_b[fid].panel.sort_values(["datetime", "instrument"])
        va = pa["factor_value"].to_numpy(dtype=np.float64)
        vb = pb["factor_value"].to_numpy(dtype=np.float64)
        keys = ["datetime", "instrument"]
        if (
            pa.empty
            or pa.duplicated(keys).any()
            or not pa[keys].reset_index(drop=True).equals(pb[keys].reset_index(drop=True))
        ):
            raise ValueError(f"Invalid panel keys for {fid}")
        if not np.array_equal(va, vb, equal_nan=True):
            raise ValueError(f"Panel mismatch for {fid}")
        na, nb = np.isnan(va), np.isnan(vb)
        nan_mismatches += int(np.sum(na != nb))
        both = (~na) & (~nb) & np.isfinite(va) & np.isfinite(vb)
        if np.any(both):
            max_abs = max(max_abs, float(np.max(np.abs(va[both] - vb[both]))))
    return {
        "common_success": len(common),
        "nan_mismatches": nan_mismatches,
        "max_abs_diff": max_abs,
    }


def run_ablation(
    name: str, specs: list[fk.FactorSpec], rs: fk.FactorRunSpec, *, timed_fast: int = 3
) -> dict[str, Any]:
    print(f"\n=== Table 3 Ablation: {name} ({len(specs)} factors) ===", flush=True)

    def mode_independent():
        results = []
        tot_phys = tot_fused = tot_hits = tot_misses = peak_cache_b = 0
        tot_query_s = 0.0
        for s in specs:
            b = fk.evaluate_factor_batch([s], rs, cache_dir=None)
            results.append(b.results[0])
            tot_phys += b.stats["provider_physical_calls"]
            tot_fused += b.stats["provider_expressions_fused"]
            tot_hits += b.stats["node_value_cache_hits"]
            tot_misses += b.stats["node_value_cache_misses"]
            tot_query_s += b.stats["provider_query_seconds"]
            peak_cache_b = max(peak_cache_b, b.stats["node_value_cache_peak_resident_bytes"])
        return results, {
            "provider_physical_calls": tot_phys,
            "provider_expressions_fused": tot_fused,
            "provider_query_seconds": round(tot_query_s, 3),
            "node_value_cache_hits": tot_hits,
            "node_value_cache_misses": tot_misses,
            "node_value_cache_peak_mb": round(peak_cache_b / (1024 * 1024), 2),
        }

    def mode_fusion_only():
        prepared_factors = [
            _prepare_factor_evaluation(
                s, rs, registry=fk.DEFAULT_OPERATOR_REGISTRY, source_profile=None
            )
            for s in specs
        ]
        execution_graph = _build_batch_execution_graph(prepared_factors, rs)
        batch_state = _BatchEvaluationState(execution_graph=execution_graph)
        provider_requests = _collect_batch_provider_requests(
            prepared_factors, rs, execution_graph, batch_state
        )
        _prefetch_provider_requests(provider_requests, batch_state)
        # Disable cross-factor local union DAG CSE while preserving provider fusion & domain interning
        batch_state.shared_node_candidates.clear()
        batch_state.execution_graph = None
        results = [
            _evaluate_prepared_factor(
                p,
                rs,
                qlib_evaluator=None,
                cache_dir=None,
                batch_state=batch_state,
                external_fields=ExternalFieldSet.coerce(None),
            )
            for p in prepared_factors
        ]
        return results, {
            "provider_physical_calls": batch_state.provider_physical_calls,
            "provider_expressions_fused": batch_state.provider_expressions_fused,
            "provider_query_seconds": round(batch_state.provider_query_seconds, 3),
            "provider_cache_hits": batch_state.provider_cache_hits,
            "provider_domain_cache_hits": batch_state.provider_domain_cache_hits,
            "node_value_cache_hits": batch_state.node_value_cache_hits,
            "node_value_cache_misses": batch_state.node_value_cache_misses,
            "node_value_cache_peak_mb": round(
                batch_state.node_value_cache_peak_resident_bytes / (1024 * 1024), 2
            ),
        }

    def mode_full_batch():
        b = fk.evaluate_factor_batch(specs, rs, cache_dir=None)
        return b.results, {
            "provider_physical_calls": b.stats["provider_physical_calls"],
            "provider_expressions_fused": b.stats["provider_expressions_fused"],
            "provider_query_seconds": round(b.stats["provider_query_seconds"], 3),
            "provider_cache_hits": b.stats["provider_cache_hits"],
            "provider_domain_cache_hits": b.stats["provider_domain_cache_hits"],
            "batch_graph_nodes": b.stats["batch_graph_nodes"],
            "batch_graph_edges": b.stats["batch_graph_edges"],
            "shared_node_candidates": b.stats["shared_node_candidates"],
            "node_value_cache_hits": b.stats["node_value_cache_hits"],
            "node_value_cache_misses": b.stats["node_value_cache_misses"],
            "node_value_cache_peak_mb": round(
                b.stats["node_value_cache_peak_resident_bytes"] / (1024 * 1024), 2
            ),
        }

    # Warm OS page cache & Qlib binaries with one full-batch call first
    res_warm, _ = mode_full_batch()
    del res_warm
    gc.collect()

    # 1) Baseline (1 warm-cache pass; also kept briefly to verify exact numerical equivalence)
    t0 = time.perf_counter()
    r_base, st_base = mode_independent()
    base_s = time.perf_counter() - t0
    print(
        f"  {'baseline_independent':24s}: p50={base_s:.3f}s (1.00x), "
        f"phys_calls={st_base['provider_physical_calls']}, "
        f"fused={st_base['provider_expressions_fused']}, "
        f"query_s={st_base['provider_query_seconds']}s, "
        f"cse_hits={st_base['node_value_cache_hits']}/{st_base['node_value_cache_misses']}",
        flush=True,
    )

    # 2) Fusion-only (3 timed runs; verify consistency against baseline on first run)
    fusion_times: list[float] = []
    st_fusion: dict[str, Any] = {}
    cmp_12: dict[str, Any] = {}
    for idx in range(timed_fast):
        gc.collect()
        t0 = time.perf_counter()
        r_f, st_fusion = mode_fusion_only()
        fusion_times.append(time.perf_counter() - t0)
        if idx == 0:
            cmp_12 = compare_panels(r_base, r_f)
        del r_f
        gc.collect()
    fusion_p50 = statistics.median(fusion_times)
    print(
        f"  {'provider_fusion_only':24s}: p50={fusion_p50:.3f}s ({base_s / fusion_p50:.2f}x), "
        f"phys_calls={st_fusion['provider_physical_calls']}, "
        f"fused={st_fusion['provider_expressions_fused']}, "
        f"query_s={st_fusion['provider_query_seconds']}s, "
        f"cse_hits={st_fusion['node_value_cache_hits']}/{st_fusion['node_value_cache_misses']}",
        flush=True,
    )

    # 3) Full batch (3 timed runs; verify consistency against baseline on first run)
    full_times: list[float] = []
    st_full: dict[str, Any] = {}
    cmp_13: dict[str, Any] = {}
    for idx in range(timed_fast):
        gc.collect()
        t0 = time.perf_counter()
        r_full, st_full = mode_full_batch()
        full_times.append(time.perf_counter() - t0)
        if idx == 0:
            cmp_13 = compare_panels(r_base, r_full)
        del r_full
        gc.collect()
    del r_base
    gc.collect()
    full_p50 = statistics.median(full_times)
    print(
        f"  {'full_batch_dag_cse':24s}: p50={full_p50:.3f}s ({base_s / full_p50:.2f}x), "
        f"phys_calls={st_full['provider_physical_calls']}, "
        f"fused={st_full['provider_expressions_fused']}, "
        f"query_s={st_full['provider_query_seconds']}s, "
        f"cse_hits={st_full['node_value_cache_hits']}/{st_full['node_value_cache_misses']}, "
        f"cache_peak={st_full['node_value_cache_peak_mb']}MB",
        flush=True,
    )
    print(f"  Consistency check: base-vs-fusion={cmp_12}, base-vs-full={cmp_13}", flush=True)

    return {
        "name": name,
        "factor_count": len(specs),
        "market": rs.market,
        "execution_backend": rs.execution_backend,
        "history_policy": rs.history_policy,
        "baseline_runs": 1,
        "optimized_timed_runs": timed_fast,
        "consistency_baseline_vs_fusion": cmp_12,
        "consistency_baseline_vs_full": cmp_13,
        "modes": [
            {
                "id": "baseline_independent",
                "samples_s": [round(base_s, 3)],
                "p50_s": round(base_s, 3),
                "speedup_vs_baseline": 1.0,
                "stats": st_base,
            },
            {
                "id": "provider_fusion_only",
                "samples_s": [round(x, 3) for x in fusion_times],
                "p50_s": round(fusion_p50, 3),
                "speedup_vs_baseline": round(base_s / fusion_p50, 2) if fusion_p50 > 0 else None,
                "stats": st_fusion,
            },
            {
                "id": "full_batch_dag_cse",
                "samples_s": [round(x, 3) for x in full_times],
                "p50_s": round(full_p50, 3),
                "speedup_vs_baseline": round(base_s / full_p50, 2) if full_p50 > 0 else None,
                "stats": st_full,
            },
        ],
    }


def main() -> None:
    logging.getLogger("qlib").setLevel(logging.WARNING)

    if len(sys.argv) not in (4, 5):
        raise SystemExit("Usage: benchmark_report_batch.py PROVIDER CATALOG OUTPUT [SMOKE_COUNT]")
    pub_uri = sys.argv[1]
    cat_path = Path(sys.argv[2])
    output = Path(sys.argv[3])
    smoke_limit = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    if len(sys.argv) == 5 and not 1 <= smoke_limit <= 158:
        raise ValueError("Smoke factor count must be between 1 and 158")

    fk.init_qlib(pub_uri)
    cat = json.loads(cat_path.read_text())
    factors = cat["factors"]

    START_TIME = "2023-01-01"
    END_TIME = "2025-11-20"
    HIST_START = "2022-01-01"

    rs_local = fk.FactorRunSpec(
        provider_uri=pub_uri,
        market="csi300",
        start_time=START_TIME,
        end_time=END_TIME,
        history_policy="instrument_observation_continuity",
        history_start_time=HIST_START,
        execution_backend="numpy",
    )

    by_source: dict[str, list[fk.FactorSpec]] = {}
    for f in factors:
        src = f.get("source_key")
        if src not in ("alpha158", "wq101"):
            continue
        expr = f.get("canonical_formula") or f.get("formula")
        if not expr:
            continue
        plan = build_execution_plan(expr).resolve(rs_local)
        if plan.runtime_status != "ready":
            continue
        if any(is_external_field(fld) for fld in plan.fields):
            continue
        by_source.setdefault(src, []).append(
            fk.FactorSpec(factor_id=f["factor_id"], factor_name=f["factor_name"], expression=expr)
        )

    targets = [
        ("alpha158_csi300_numpy", by_source["alpha158"]),
        ("wq101_csi300_numpy", by_source["wq101"]),
    ]
    if [len(specs) for _, specs in targets] != [158, 82]:
        raise ValueError("Expected 158 Alpha158 and 82 WQ101 formulas")
    if smoke_limit > 0:
        targets = [(f"smoke_{smoke_limit}", by_source["alpha158"][:smoke_limit])]

    ablations = []
    for aname, specs in targets:
        ablations.append(
            run_ablation(aname, specs, rs_local, timed_fast=3 if smoke_limit == 0 else 1)
        )
        output.write_text(
            json.dumps(
                {
                    "window": f"{START_TIME}..{END_TIME} (history_start={HIST_START})",
                    "ablations": ablations,
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
            + "\n"
        )

    print("\n=== TABLE 3 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
