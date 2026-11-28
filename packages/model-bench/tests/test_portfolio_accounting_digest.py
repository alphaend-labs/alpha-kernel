from pathlib import Path

import pytest
import yaml

from model_bench.core.config import resolve_config
from model_bench.core.config_spec import ConfigValidationError

FIXTURES = Path(__file__).parent / "fixtures" / "portfolio_accounting_digest"


@pytest.mark.spec("SPEC-0001")
def test_reparse_frozen_portfolio_accounting_configs(monkeypatch):
    monkeypatch.delenv("ALPHA_KERNEL_DATA_ROOT", raising=False)
    monkeypatch.delenv("ALPHA_KERNEL_FACTOR_ROOT", raising=False)

    results = {}
    for profile in ("qlib_daily", "forward_return", "implicit"):
        path = FIXTURES / profile / "resolved_config.yaml"
        frozen_runtime = yaml.safe_load(path.read_text(encoding="utf-8"))["runtime"]
        resolved = resolve_config(path, validate=False)
        runtime = resolved["runtime"]
        assert runtime["config_digest"] == frozen_runtime["config_digest"]
        assert runtime["contract_digest"] == frozen_runtime["contract_digest"]
        results[profile] = runtime["contract_digest"]

    assert len(set(results.values())) == 3


@pytest.mark.spec("SPEC-0001")
@pytest.mark.spec("SPEC-0020")
def test_versioned_account_config_retains_qlib_daily_contract(monkeypatch):
    monkeypatch.delenv("ALPHA_KERNEL_DATA_ROOT", raising=False)
    monkeypatch.delenv("ALPHA_KERNEL_FACTOR_ROOT", raising=False)
    implicit = FIXTURES / "implicit" / "resolved_config.yaml"
    qlib_daily = FIXTURES / "qlib_daily" / "resolved_config.yaml"
    frozen = yaml.safe_load(qlib_daily.read_text(encoding="utf-8"))["runtime"]
    comparison = ["contract.comparison_group=synthetic"]
    versioned = [*comparison, "eval.backtest.accounting_contract_version=1"]

    with pytest.raises(ConfigValidationError, match="accounting_contract_version"):
        resolve_config(implicit, overrides=comparison)
    with pytest.raises(ConfigValidationError, match="accounting_profile has been removed"):
        resolve_config(qlib_daily, overrides=versioned)

    account = resolve_config(implicit, overrides=versioned)
    numpy_account = resolve_config(
        implicit,
        overrides=[*versioned, "eval.backtest.execution.execution_backend=numpy"],
    )
    assert account["runtime"]["contract_digest"] == frozen["contract_digest"]
    assert numpy_account["runtime"]["contract_digest"] == frozen["contract_digest"]
    assert account["runtime"]["config_digest"] != frozen["config_digest"]

    assert "accounting_profile" not in account["eval"]["backtest"]["execution"]


@pytest.mark.spec("SPEC-0020")
def test_layered_overlay_preserves_the_inherited_account_contract(monkeypatch):
    monkeypatch.delenv("ALPHA_KERNEL_DATA_ROOT", raising=False)
    monkeypatch.delenv("ALPHA_KERNEL_FACTOR_ROOT", raising=False)
    qlib_daily = FIXTURES / "qlib_daily" / "resolved_config.yaml"
    implicit = FIXTURES / "implicit" / "resolved_config.yaml"
    layered = ["eval.backtest.engine=layered"]
    historical = resolve_config(qlib_daily, overrides=layered, validate=False)
    migrated = resolve_config(
        implicit, overrides=[*layered, "eval.backtest.accounting_contract_version=1"]
    )
    assert migrated["runtime"]["contract_digest"] == historical["runtime"]["contract_digest"]
    assert migrated["runtime"]["config_digest"] != historical["runtime"]["config_digest"]
