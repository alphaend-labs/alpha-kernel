import pandas as pd
import pytest
import yaml

from factor_kernel.portfolio import (
    build_portfolio_backtest_input,
    resolve_portfolio_v1_backtest_defaults,
    validate_portfolio_v1_eval_requirements,
)
from model_bench.core.config import resolve_config

REMOVED_PROFILE_ERROR = "execution.accounting_profile has been removed"


@pytest.mark.spec("SPEC-0020")
@pytest.mark.parametrize("entry_price", ["open", "close"])
@pytest.mark.parametrize("profile", ["forward_return", "qlib_daily"])
def test_yaml_and_eval_reject_removed_profile(tmp_path, entry_price, profile):
    cfg = {
        "engine": "portfolio_v1",
        "construction": {"top_k": 1},
        "execution": {"accounting_profile": profile, "entry_price": entry_price},
    }
    path = tmp_path / "backtest.yaml"
    path.write_text(yaml.safe_dump({"eval": {"backtest": cfg}}), encoding="utf-8")
    with pytest.raises(ValueError, match=REMOVED_PROFILE_ERROR):
        resolve_config(path)

    resolved = resolve_portfolio_v1_backtest_defaults(cfg)
    with pytest.raises(ValueError, match=REMOVED_PROFILE_ERROR):
        validate_portfolio_v1_eval_requirements(resolved, load_feature_panel=True)
    with pytest.raises(ValueError, match=REMOVED_PROFILE_ERROR):
        build_portfolio_backtest_input(
            prediction_df=pd.DataFrame(),
            execution_panel_df=pd.DataFrame(),
            backtest_cfg=resolved,
            metric_names=None,
        )


@pytest.mark.spec("SPEC-0020")
def test_historical_close_config_is_parseable_but_cannot_run_or_join_a_group(tmp_path):
    from model_bench.evaluation.config import resolve_eval_defaults, validate_eval_config

    panel_path = tmp_path / "feature_panel.parquet"
    panel_path.touch()
    path = tmp_path / "historical.yaml"
    path.write_text(
        f"""
        eval:
          enabled: true
          load_feature_panel: true
          feature_panel_path: {panel_path}
          backtest:
            engine: portfolio_v1
            construction:
              top_k: 1
            execution:
              accounting_profile: forward_return
              entry_price: close
        """,
        encoding="utf-8",
    )
    historical = resolve_config(path, validate=False)
    with pytest.raises(ValueError, match=REMOVED_PROFILE_ERROR):
        validate_eval_config(resolve_eval_defaults(historical))

    override = "contract.comparison_group=new_comparison"
    with pytest.raises(ValueError, match=REMOVED_PROFILE_ERROR):
        resolve_config(path, overrides=[override])
