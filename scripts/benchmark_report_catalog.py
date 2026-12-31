"""Replay the public catalog benchmark with separate timing and memory passes."""

from __future__ import annotations

import gc
import json
import logging
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

import factor_kernel.api as fk
from factor_kernel.factors.expr.execution_plan import build_execution_plan
from factor_kernel.factors.external_fields import is_external_field

START_TIME = "2023-01-01"
END_TIME = "2025-11-20"
HIST_START = "2022-01-01"


def build_run_spec(
    pub_uri: str,
    market: str,
    backend: str,
    history_policy: str = "instrument_observation_continuity",
) -> fk.FactorRunSpec:
    return fk.FactorRunSpec(
        provider_uri=pub_uri,
        market=market,
        start_time=START_TIME,
        end_time=END_TIME,
        history_policy=history_policy,
        history_start_time=HIST_START
        if history_policy == "instrument_observation_continuity"
        else None,
        execution_backend=backend,
    )


def split_by_profile(
    items: list[tuple[fk.FactorSpec, str | None]],
) -> dict[str | None, list[fk.FactorSpec]]:
    groups: dict[str | None, list[fk.FactorSpec]] = {}
    for fs, sp in items:
        groups.setdefault(sp, []).append(fs)
    return groups


def run_grouped_batch(items: list[tuple[fk.FactorSpec, str | None]], rs: fk.FactorRunSpec):
    groups = split_by_profile(items)
    all_results = []
    agg_stats: dict[str, Any] = {}
    for sp, specs in groups.items():
        res = fk.evaluate_factor_batch(specs, rs, source_profile=sp, cache_dir=None)
        if len(res.results) != len(specs) or any(r.status != "success" for r in res.results):
            raise ValueError("Incomplete evaluation")
        all_results.extend(res.results)
        for k, v in res.stats.items():
            if isinstance(v, (int, float)):
                if "peak" in k:
                    agg_stats[k] = max(agg_stats.get(k, 0), v)
                else:
                    agg_stats[k] = agg_stats.get(k, 0) + v
    return all_results, agg_stats


def compare_panels_detailed(res_a, res_b) -> dict[str, Any]:
    map_a = {r.spec.factor_id: r for r in res_a if r.status == "success"}
    map_b = {r.spec.factor_id: r for r in res_b if r.status == "success"}
    common = sorted(set(map_a) & set(map_b))
    if not common or len(common) != len(res_a) or len(common) != len(res_b):
        raise ValueError("Unmatched factor IDs")
    max_abs = 0.0
    max_rel = 0.0
    nan_mismatches = 0
    total_rows = 0
    worst_factor = None
    factors_gt_abs_1e9 = 0
    keys_gt_abs_1e9 = 0
    factors_gt_rel_1e9 = 0
    keys_gt_rel_1e9 = 0
    rel_outliers: list[dict[str, Any]] = []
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
            raise ValueError(f"Unaligned keys for {fid}")
        if np.isinf(va).any() or np.isinf(vb).any():
            raise ValueError(f"Infinite values for {fid}")
        total_rows += len(va)
        na = np.isnan(va)
        nb = np.isnan(vb)
        nan_mismatches += int(np.sum(na != nb))
        both = (~na) & (~nb) & np.isfinite(va) & np.isfinite(vb)
        if np.any(both):
            a = va[both]
            b = vb[both]
            ad = np.abs(a - b)
            denom = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
            rd = ad / denom
            d_abs = float(np.max(ad))
            d_rel = float(np.max(rd))
            c_abs = int(np.sum(ad > 1e-9))
            c_rel = int(np.sum(rd > 1e-9))
            if c_abs > 0:
                factors_gt_abs_1e9 += 1
                keys_gt_abs_1e9 += c_abs
            if c_rel > 0:
                factors_gt_rel_1e9 += 1
                keys_gt_rel_1e9 += c_rel
                rel_outliers.append(
                    {
                        "factor_id": fid,
                        "keys_gt_rel_1e9": c_rel,
                        "max_abs_diff": d_abs,
                        "max_rel_diff": d_rel,
                    }
                )
            if d_abs > max_abs:
                max_abs = d_abs
                worst_factor = fid
            if d_rel > max_rel:
                max_rel = d_rel
    rel_outliers.sort(key=lambda x: (-x["keys_gt_rel_1e9"], -x["max_rel_diff"]))
    return {
        "pandas_success": len(map_a),
        "numpy_success": len(map_b),
        "common_success": len(common),
        "compared_rows": total_rows,
        "nan_mismatches": nan_mismatches,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "worst_factor": worst_factor,
        "factors_gt_1e9": factors_gt_abs_1e9,
        "keys_gt_1e9": keys_gt_abs_1e9,
        "factors_gt_rel_1e9": factors_gt_rel_1e9,
        "keys_gt_rel_1e9": keys_gt_rel_1e9,
        "rel_outliers_top10": rel_outliers[:10],
    }


def main() -> None:
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] != "--smoke"):
        raise SystemExit("Usage: benchmark_report_catalog.py PROVIDER CATALOG OUTPUT [--smoke]")
    smoke = len(sys.argv) == 5
    logging.getLogger("qlib").setLevel(logging.WARNING)

    pub_uri = sys.argv[1]
    cat_path = Path(sys.argv[2])
    output = Path(sys.argv[3])

    fk.init_qlib(pub_uri)
    cat = json.loads(cat_path.read_text())
    factors = cat["factors"]

    probe_rs = build_run_spec(pub_uri, "csi300", "numpy")

    all_ohlcv_specs: list[tuple[fk.FactorSpec, str | None]] = []
    ext_skipped = 0
    blocked_skipped = 0

    for f in factors:
        src = f.get("source_key")
        expr = f.get("canonical_formula") or f.get("formula")
        if not expr:
            blocked_skipped += 1
            continue
        sp = "gtja191_dolphindb_v1" if src == "gtja191" else None
        plan = build_execution_plan(expr, source_profile=sp).resolve(probe_rs)
        if plan.runtime_status != "ready":
            blocked_skipped += 1
            continue
        if any(is_external_field(fld) for fld in plan.fields):
            ext_skipped += 1
            continue
        fs = fk.FactorSpec(factor_id=f["factor_id"], factor_name=f["factor_name"], expression=expr)

        all_ohlcv_specs.append((fs, sp))

    ready = len(all_ohlcv_specs)
    if (len(factors), ready, ext_skipped, blocked_skipped) != (958, 745, 22, 191):
        raise ValueError(
            f"Unexpected catalog counts: {len(factors)}, {ready}, {ext_skipped}, {blocked_skipped}"
        )
    if smoke:
        all_ohlcv_specs = [
            next(pair for pair in all_ohlcv_specs if pair[1] == profile)
            for profile in (None, "gtja191_dolphindb_v1")
        ]
    rs_pd = build_run_spec(
        pub_uri, "csi300", "pandas", history_policy="instrument_observation_continuity"
    )
    rs_np = build_run_spec(
        pub_uri, "csi300", "numpy", history_policy="instrument_observation_continuity"
    )
    rs_hyb = build_run_spec(pub_uri, "csi300", "numpy", history_policy="provider_extended_window")

    t_w0 = time.perf_counter()
    res_pd, _ = run_grouped_batch(all_ohlcv_specs, rs_pd)
    t_w1 = time.perf_counter()
    res_np, _ = run_grouped_batch(all_ohlcv_specs, rs_np)
    t_w2 = time.perf_counter()
    comp_all = compare_panels_detailed(res_pd, res_np)
    sample_ok = next((r for r in res_np if r.status == "success"), None)
    n_dates = int(sample_ok.stats["num_dates"]) if sample_ok else 0
    n_insts = int(sample_ok.stats["num_instruments"]) if sample_ok else 0
    print(
        f"  Warmup+consistency done: pd={t_w1 - t_w0:.1f}s, np={t_w2 - t_w1:.1f}s, "
        f"ok={comp_all['common_success']}/{len(all_ohlcv_specs)}, nan_mm={comp_all['nan_mismatches']}, "
        f"keys_gt_rel_1e9={comp_all['keys_gt_rel_1e9']}/{comp_all['compared_rows']} "
        f"({comp_all['factors_gt_rel_1e9']} factors)",
        flush=True,
    )
    print(
        "  catalog_all rel outliers:",
        json.dumps(comp_all["rel_outliers_top10"], ensure_ascii=False),
        flush=True,
    )
    del res_pd, res_np
    gc.collect()

    # 2 timed alternating runs for pandas & numpy
    pd_times, np_times = [], []
    last_stats_np: dict[str, Any] = {}
    for r_idx in range(2):
        order = (
            [("pandas", rs_pd), ("numpy", rs_np)]
            if r_idx % 2 == 0
            else [("numpy", rs_np), ("pandas", rs_pd)]
        )
        for bname, rs in order:
            gc.collect()
            t0 = time.perf_counter()
            res_cur, stats_cur = run_grouped_batch(all_ohlcv_specs, rs)
            dt = time.perf_counter() - t0
            del res_cur
            gc.collect()
            if bname == "pandas":
                pd_times.append(dt)
            else:
                np_times.append(dt)
                last_stats_np = stats_cur
            print(f"  Timed pass {r_idx + 1} {bname}: {dt:.3f}s", flush=True)

    # Dedicated single-pass tracemalloc for local numpy
    gc.collect()
    tracemalloc.start()
    res_mem, _ = run_grouped_batch(all_ohlcv_specs, rs_np)
    _, np_peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del res_mem
    gc.collect()
    print(f"  Peak tracemalloc (numpy): {np_peak_b / (1024 * 1024):.1f} MB", flush=True)

    # Single warm-cache timed run for slow hybrid (provider_extended_window)
    gc.collect()
    t0 = time.perf_counter()
    res_hyb, last_stats_hyb = run_grouped_batch(all_ohlcv_specs, rs_hyb)
    hyb_dt = time.perf_counter() - t0
    hyb_ok = sum(1 for r in res_hyb if r.status == "success")
    del res_hyb
    gc.collect()
    print(
        f"  Timed pass (1x warm-cache) hybrid: {hyb_dt:.3f}s (ok={hyb_ok}/{len(all_ohlcv_specs)})",
        flush=True,
    )

    pd_p50 = statistics.median(pd_times)
    np_p50 = statistics.median(np_times)

    row = {
        "id": "smoke" if smoke else "catalog_all_csi300",
        "market": "csi300",
        "factor_count": len(all_ohlcv_specs),
        "num_dates": n_dates,
        "num_instruments": n_insts,
        "timed_runs": 2,
        "hybrid_timed_runs": 1,
        "hybrid_ok": hyb_ok,
        "hybrid_samples_s": [round(hyb_dt, 3)],
        "pandas_samples_s": [round(x, 3) for x in pd_times],
        "numpy_samples_s": [round(x, 3) for x in np_times],
        "hybrid_p50_s": round(hyb_dt, 3),
        "pandas_p50_s": round(pd_p50, 3),
        "numpy_p50_s": round(np_p50, 3),
        "numpy_vs_pandas_speedup": round(pd_p50 / np_p50, 2) if np_p50 > 0 else None,
        "numpy_peak_tracemalloc_mb": round(np_peak_b / (1024 * 1024), 1),
        "comparison_pandas_vs_numpy": comp_all,
        "hybrid_batch_stats": {
            "provider_physical_calls": last_stats_hyb.get("provider_physical_calls"),
            "provider_expressions_fused": last_stats_hyb.get("provider_expressions_fused"),
            "node_value_cache_hits": last_stats_hyb.get("node_value_cache_hits"),
        },
        "numpy_batch_stats": {
            "provider_physical_calls": last_stats_np.get("provider_physical_calls"),
            "provider_expressions_fused": last_stats_np.get("provider_expressions_fused"),
            "batch_graph_nodes": last_stats_np.get("batch_graph_nodes"),
            "shared_node_candidates": last_stats_np.get("shared_node_candidates"),
            "node_value_cache_hits": last_stats_np.get("node_value_cache_hits"),
            "node_value_cache_misses": last_stats_np.get("node_value_cache_misses"),
            "node_value_cache_peak_mb": round(
                last_stats_np.get("node_value_cache_peak_resident_bytes", 0) / (1024 * 1024), 1
            ),
            "provider_value_peak_mb": round(
                last_stats_np.get("provider_value_peak_resident_bytes", 0) / (1024 * 1024), 1
            ),
            "final_materialized_mb": round(
                last_stats_np.get("final_materialized_bytes", 0) / (1024 * 1024), 1
            ),
        },
    }
    payload = {
        "window": f"{START_TIME}..{END_TIME} (history_start={HIST_START})",
        "catalog_summary": {
            "total_unique": len(factors),
            "ohlcv_ready": ready,
            "ext_field_skipped": ext_skipped,
            "blocked_skipped": blocked_skipped,
        },
        "workloads": [row],
    }
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
