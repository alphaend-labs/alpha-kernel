"""Structural config spec tests (internal issue #132, batch 1)."""

from __future__ import annotations

import glob

import pytest

from model_bench.cli import main, run_validate
from model_bench.core.config import resolve_config
from model_bench.core.config_spec import (
    ConfigValidationError,
    TabularSection,
    TrainSection,
    allowed_fields_index,
    validate_config,
)
from repo_env import config_file

# Verifies SPEC-0001; see specs/SPEC-0001-experiment-config.md
pytestmark = pytest.mark.spec("SPEC-0001")

BASE_CONFIG = config_file("config.yaml")
EXPERIMENT_CONFIG = config_file("experiment/daily_alpha158_patchtst_1d.yaml")


def all_checked_in_configs() -> list[str]:
    factor_configs = sorted(glob.glob(config_file("factors/alpha150_*portfolio.yaml")))
    return [BASE_CONFIG, *sorted(glob.glob(config_file("experiment/*.yaml"))), *factor_configs]


@pytest.mark.parametrize("config_path", all_checked_in_configs())
def test_checked_in_configs_satisfy_structural_spec(config_path: str) -> None:
    # Guards against a config drifting out of the spec, and against the spec
    # being tightened without cleaning up the configs in the same PR.
    resolve_config(config_path)


def test_mistyped_key_is_rejected_with_suggestion() -> None:
    with pytest.raises(ConfigValidationError) as excinfo:
        resolve_config(EXPERIMENT_CONFIG, overrides=["train.enabld=true"])

    message = str(excinfo.value)
    assert "train.enabld: unknown key under 'train'" in message
    assert "did you mean 'enabled'?" in message


def test_mistyped_top_level_section_is_rejected_with_suggestion() -> None:
    with pytest.raises(ConfigValidationError) as excinfo:
        resolve_config(EXPERIMENT_CONFIG, overrides=["trian.enabled=true"])

    message = str(excinfo.value)
    assert "trian: unknown top-level section" in message
    assert "did you mean 'train'?" in message


def test_mistyped_factor_combination_key_is_rejected() -> None:
    factor_config = config_file("factors/alpha150_equal_weight_portfolio.yaml")
    with pytest.raises(ConfigValidationError) as excinfo:
        resolve_config(factor_config, overrides=["factor_combination.mothod=equal_weight"])

    message = str(excinfo.value)
    assert "factor_combination.mothod" in message
    assert "did you mean 'method'?" in message


def test_mistyped_neutralization_key_is_rejected() -> None:
    factor_config = config_file("factors/alpha150_equal_weight_neutralized_portfolio.yaml")
    with pytest.raises(ConfigValidationError, match=r"neutralization\.min_observatons"):
        resolve_config(
            factor_config,
            overrides=["factor_combination.neutralization.min_observatons=30"],
        )


def test_mistyped_nested_key_is_rejected() -> None:
    with pytest.raises(ConfigValidationError, match=r"train\.model\.familly"):
        resolve_config(EXPERIMENT_CONFIG, overrides=["train.model.familly=window_seq"])


def test_wrong_type_is_rejected() -> None:
    with pytest.raises(ConfigValidationError, match="runtime.seed"):
        resolve_config(EXPERIMENT_CONFIG, overrides=["runtime.seed=not-an-int"])


@pytest.mark.parametrize(
    "override",
    [
        "eval.backtest.some_engine_option=1",
        "train.kronos.some_kronos_option=1",
        "data.some_data_option=true",
        "outputs.some_output_path=/tmp/x",
    ],
)
def test_sections_owned_by_other_contracts_stay_passthrough(override: str) -> None:
    # Batch 1 deliberately does not model these; tightening them is batch 2.
    resolve_config(EXPERIMENT_CONFIG, overrides=[override])


def test_validate_false_skips_the_spec() -> None:
    config = resolve_config(EXPERIMENT_CONFIG, overrides=["train.enabld=true"], validate=False)

    assert config["train"]["enabld"] is True


def test_validation_does_not_mutate_the_config() -> None:
    # Pydantic coercions must be discarded: the resolved dict is the artifact
    # that gets digested and written to resolved_config.yaml.
    config = {"runtime": {"seed": "7"}}
    validate_config(config)

    assert config == {"runtime": {"seed": "7"}}


def test_allowed_fields_index_covers_nested_sections() -> None:
    index = allowed_fields_index()

    assert "train" in index[""]
    assert "enabled" in index["train"]
    assert "family" in index["train.model"]
    assert "names" in index["train.metric"]
    assert "save_rankic_curve" in index["eval.plots"]
    assert "method" in index["factor_combination"]
    assert "enabled" in index["factor_combination.neutralization"]
    assert "kind" in index["factor_combination.neutralization.exposures"]


def test_spec_models_every_key_the_defaults_resolver_sets() -> None:
    # If training/config.py grows a default, the spec must grow the key too --
    # otherwise `--set` on that key would be rejected while the resolver still
    # writes it.
    from model_bench.training.config import resolve_train_defaults

    resolved = resolve_train_defaults({})

    assert set(resolved["train"]) <= set(TrainSection.model_fields)


def test_spec_models_every_tabular_default() -> None:
    from model_bench.training.config import resolve_train_defaults

    resolved = resolve_train_defaults({"train": {"backend": "tabular"}})

    assert set(resolved["train"]) <= set(TrainSection.model_fields)
    assert set(resolved["train"]["tabular"]) <= set(TabularSection.model_fields)


def test_validate_subcommand_reports_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_validate([BASE_CONFIG, EXPERIMENT_CONFIG]) == 0
    assert "2/2 configs valid." in capsys.readouterr().out

    assert run_validate([EXPERIMENT_CONFIG, "--set", "train.enabld=true"]) == 1
    assert "0/1 configs valid." in capsys.readouterr().out


def test_main_dispatches_the_validate_subcommand() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["validate", BASE_CONFIG])

    assert excinfo.value.code == 0
