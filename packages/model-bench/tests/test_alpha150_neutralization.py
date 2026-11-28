from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repo_env import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from alpha150_neutralization import (  # noqa: E402
    apply_configured_neutralization,
    write_neutralization_artifacts,
)


def _combined_panel() -> pd.DataFrame:
    instruments = [f"S{index}" for index in range(8)]
    return pd.DataFrame(
        {
            "datetime": pd.Timestamp("2024-01-02"),
            "instrument": instruments,
            "factor_id": "combined",
            "factor_name": "Combined",
            "factor_value": np.linspace(-2.0, 3.0, 8),
        }
    )


def _config(*, enabled: bool) -> dict:
    return {
        "neutralization": {
            "enabled": enabled,
            "exposures": [
                {
                    "name": "industry",
                    "column": "industry",
                    "kind": "categorical",
                    "transform": "identity",
                },
                {
                    "name": "size",
                    "column": "market_cap",
                    "kind": "continuous",
                    "transform": "log",
                },
            ],
            "min_observations": 6,
            "min_residual_dof": 2,
            "missing_exposure_policy": "drop",
            "insufficient_policy": "raise",
        }
    }


def test_disabled_neutralization_preserves_the_original_panel_object() -> None:
    panel = _combined_panel()

    applied = apply_configured_neutralization(
        panel,
        combination_cfg=_config(enabled=False),
        exposure_panel_path=None,
        label_panel=panel[["datetime", "instrument"]].assign(label_1d=0.0),
        target_col="label_1d",
    )

    assert applied.panel is panel
    assert applied.raw_panel is panel
    assert applied.metrics_payload() == {"enabled": False}


def test_enabled_neutralization_requires_explicit_exposure_panel() -> None:
    panel = _combined_panel()

    with pytest.raises(ValueError, match="--exposure-panel"):
        apply_configured_neutralization(
            panel,
            combination_cfg=_config(enabled=True),
            exposure_panel_path=None,
            label_panel=panel[["datetime", "instrument"]].assign(label_1d=0.0),
            target_col="label_1d",
        )


def test_enabled_stage_writes_raw_residual_and_diagnostics(tmp_path: Path) -> None:
    panel = _combined_panel()
    exposure_path = tmp_path / "exposure.parquet"
    pd.DataFrame(
        {
            "datetime": pd.Timestamp("2024-01-02"),
            "instrument": panel["instrument"],
            "industry": ["A"] * 4 + ["B"] * 4,
            "market_cap": np.exp(np.linspace(1.0, 2.0, 8)),
        }
    ).to_parquet(exposure_path, index=False)
    labels = panel[["datetime", "instrument"]].copy()
    labels["label_1d"] = np.linspace(-0.3, 0.4, 8)

    applied = apply_configured_neutralization(
        panel,
        combination_cfg=_config(enabled=True),
        exposure_panel_path=exposure_path,
        label_panel=labels,
        target_col="label_1d",
    )
    (tmp_path / "run" / "data").mkdir(parents=True)
    (tmp_path / "run" / "metrics").mkdir()
    write_neutralization_artifacts(tmp_path / "run", applied)

    assert applied.enabled
    assert applied.panel["factor_value"].notna().all()
    assert (tmp_path / "run/data/combined_factor_raw.parquet").is_file()
    assert (tmp_path / "run/data/neutralization_coefficients.parquet").is_file()
    assert (tmp_path / "run/metrics/neutralization_daily.parquet").is_file()
    assert (tmp_path / "run/metrics/neutralization_ic_daily.parquet").is_file()
