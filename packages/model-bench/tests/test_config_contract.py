from pathlib import Path

import pytest

from model_bench.core.config import compute_config_digest, resolve_config
from model_bench.core.config_contract import (
    AblationSpec,
    AblationValidationError,
    ConfigLockError,
    compute_contract_digest,
    validate_ablation_group,
    validate_contract,
)
from model_bench.training.config import resolve_train_defaults

ROOT = Path(__file__).parents[1]


def test_profile_resolves_a_stable_multi_horizon_contract() -> None:
    profile = resolve_config(ROOT / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml")
    experiment = resolve_config(
        ROOT / "configs/experiment/daily_alpha158_profile_informer_h123.yaml"
    )

    assert profile["labels"]["horizons"] == [1, 5, 10]
    assert profile["labels"]["label_cols"] == ["label_1d", "label_5d", "label_10d"]
    assert profile["data"]["provider_uri"].endswith("/qlib_data/cn_data")
    assert profile["features"]["raw_kline_fields"]["close"] == "$close"
    assert profile["trading_filter"]["strict_field_check"] is False
    assert profile["reference"]["clickhouse"]["database"] == "quant_ods"
    assert profile["dataset"]["cross_section"]["pad_value"] == 0.0
    assert profile["eval"]["prediction_splits"] == ["valid", "test"]
    assert "horizons" not in profile["eval"]
    assert profile["paths"]["feature_dir"].endswith("/features")
    assert profile["train"]["prefetch_factor"] == 2
    assert experiment["train"]["model"]["output_dim"] is None
    assert resolve_train_defaults(experiment)["train"]["model"]["output_dim"] == 3
    assert profile["contract"]["enforce"] is True
    assert len(profile["runtime"]["contract_digest"]) == 40
    assert profile["runtime"]["contract_digest"] == experiment["runtime"]["contract_digest"]
    assert compute_contract_digest(profile) == compute_contract_digest(experiment)


def test_model_output_dim_defaults_to_profile_label_count() -> None:
    profile = resolve_config(ROOT / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml")
    profile["train"]["enabled"] = True
    profile["train"]["model"] = {
        "name": "informer",
        "module_path": "model_bench.models.informer",
    }

    resolved = resolve_train_defaults(profile)

    assert resolved["train"]["model"]["output_dim"] == 3


def test_classification_output_dim_stays_unresolved_until_dataset_metadata() -> None:
    resolved = resolve_train_defaults(
        {
            "labels": {"label_cols": ["lob_label_h10"]},
            "train": {
                "model": {
                    "task_type": "classification",
                }
            },
        }
    )

    assert resolved["train"]["model"]["output_dim"] is None


def test_enforced_contract_rejects_model_target_mismatch() -> None:
    config = {
        "contract": {"name": "mismatch", "enforce": True},
        "labels": {"horizons": [1, 5], "label_cols": ["label_1d", "label_5d"]},
        "train": {
            "enabled": True,
            "backend": "pytorch",
            "model": {"output_dim": 1},
        },
    }

    with pytest.raises(ValueError, match="output_dim"):
        validate_contract(config)


def test_enforced_contract_does_not_compare_classification_head_to_label_columns() -> None:
    config = {
        "contract": {"name": "classification", "enforce": True},
        "labels": {"horizons": [10], "label_cols": ["lob_label_h10"]},
        "train": {
            "enabled": True,
            "backend": "pytorch",
            "model": {"output_dim": 3, "task_type": "classification"},
        },
    }

    validate_contract(config)


def test_enforced_contract_rejects_missing_reference_flags() -> None:
    config = {
        "contract": {"name": "filter-mismatch", "enforce": True},
        "trading_filter": {"enabled": True, "flag_source": "reference"},
        "reference": {"enabled": False},
    }

    with pytest.raises(ValueError, match="reference.enabled=true"):
        validate_contract(config)


def test_contract_metadata_does_not_change_legacy_config_digest() -> None:
    base = {"runtime": {"seed": 42}, "train": {"enabled": True}}
    with_metadata = {
        **base,
        "contract": {
            "name": "comparison",
            "schema_version": "1",
            "enforce": True,
            "comparison_group": "group",
        },
    }

    assert compute_config_digest(base) == compute_config_digest(with_metadata)


def test_contract_digest_tracks_evaluation_semantics() -> None:
    base = {
        "eval": {
            "horizons": [1, 5, 10],
            "prediction_splits": ["valid", "test"],
            "metrics": ["rankic", "icir"],
            "load_feature_panel": True,
        }
    }
    for key, value in (
        ("horizons", [1]),
        ("prediction_splits", ["test"]),
        ("metrics", ["mse"]),
        ("load_feature_panel", False),
    ):
        changed = {"eval": {**base["eval"], key: value}}
        assert compute_contract_digest(base) != compute_contract_digest(changed)


def test_execution_backend_does_not_change_contract_digest() -> None:
    base = {
        "eval": {
            "backtest": {
                "execution": {
                    "accounting_profile": "qlib_daily",
                    "execution_backend": "pandas",
                }
            }
        }
    }
    changed = {
        "eval": {
            "backtest": {
                "execution": {
                    "accounting_profile": "qlib_daily",
                    "execution_backend": "numpy",
                }
            }
        }
    }

    assert compute_contract_digest(base) == compute_contract_digest(changed)


def test_cost_mode_spelling_does_not_change_contract_digest() -> None:
    base = {
        "eval": {
            "backtest": {
                "engine": "portfolio_v1",
                "costs": {"cost_mode": "separate_slippage"},
            }
        }
    }
    changed = {
        "eval": {
            "backtest": {
                "engine": "portfolio_v1",
                "costs": {"cost_mode": " Separate_Slippage "},
            }
        }
    }

    assert compute_contract_digest(base) == compute_contract_digest(changed)


def test_enforced_profile_allows_execution_backend_override() -> None:
    resolved = resolve_config(
        ROOT / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml",
        overrides=["eval.backtest.execution.execution_backend=numpy"],
    )

    assert resolved["eval"]["backtest"]["execution"]["execution_backend"] == "numpy"


def test_validate_false_skips_optional_contract_validation(tmp_path) -> None:
    path = tmp_path / "invalid_contract.yaml"
    path.write_text(
        """
contract:
  name: invalid
  enforce: true
labels:
  horizons: [1, 5]
  label_cols: [label_1d]
train:
  enabled: true
  backend: pytorch
  model:
    output_dim: 1
""",
        encoding="utf-8",
    )

    resolved = resolve_config(path, validate=False)
    assert resolved["contract"]["enforce"] is True


def test_enforced_profile_rejects_semantic_override(tmp_path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        """
contract:
  name: locked
  enforce: true
data:
  market: csi500
labels:
  horizons: [1]
  label_cols: [label_1d]
""",
        encoding="utf-8",
    )
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        """
extends: [profile.yaml]
data:
  market: csi300
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigLockError, match="data"):
        resolve_config(experiment)


def test_enforced_profile_deduplicates_diamond_extends(tmp_path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        """
contract:
  name: locked
  enforce: true
data:
  market: csi500
labels:
  horizons: [1]
  label_cols: [label_1d]
""",
        encoding="utf-8",
    )
    mid_a = tmp_path / "mid_a.yaml"
    mid_a.write_text("extends: [profile.yaml]\n", encoding="utf-8")
    mid_b = tmp_path / "mid_b.yaml"
    mid_b.write_text("extends: [profile.yaml]\n", encoding="utf-8")
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        "extends: [mid_a.yaml, mid_b.yaml]\n",
        encoding="utf-8",
    )

    resolved = resolve_config(experiment)
    assert resolved["data"]["market"] == "csi500"


def test_validate_config_precedes_profile_lock_error() -> None:
    with pytest.raises(ValueError, match="train.enabld: unknown key"):
        resolve_config(
            ROOT / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml",
            overrides=["train.enabld=true"],
        )


def test_enforced_profile_allows_declared_ablation_override(tmp_path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        """
contract:
  name: locked
  enforce: true
dataset:
  lookback: 40
data:
  market: csi500
labels:
  horizons: [1]
  label_cols: [label_1d]
""",
        encoding="utf-8",
    )
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        """
extends: [profile.yaml]
dataset:
  lookback: 20
""",
        encoding="utf-8",
    )

    resolved = resolve_config(
        experiment,
        contract_variation_paths=("dataset.lookback",),
    )
    assert resolved["dataset"]["lookback"] == 20


def test_enforced_profile_allows_runtime_and_model_overrides(tmp_path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        """
contract:
  name: locked
  enforce: true
data:
  market: csi500
labels:
  horizons: [1]
  label_cols: [label_1d]
""",
        encoding="utf-8",
    )
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        """
extends: [profile.yaml]
runtime:
  device: cpu
train:
  model:
    name: patchtst
""",
        encoding="utf-8",
    )

    resolved = resolve_config(experiment)
    assert resolved["runtime"]["device"] == "cpu"
    assert resolved["train"]["model"]["name"] == "patchtst"


def test_enforced_profile_rejects_locked_cli_override() -> None:
    with pytest.raises(ConfigLockError, match="data.market"):
        resolve_config(
            ROOT / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml",
            overrides=["data.market=csi300"],
        )


def test_ablation_accepts_declared_variation_and_runtime_metadata() -> None:
    report = validate_ablation_group(
        [
            {
                "dataset": {"lookback": 20},
                "runtime": {"device": "cuda:1"},
                "experiment": {"name": "lookback20"},
            },
            {
                "dataset": {"lookback": 60},
                "runtime": {"device": "cuda:5"},
                "experiment": {"name": "lookback60"},
            },
        ],
        AblationSpec(name="lookback", varied_paths=("dataset.lookback",)),
    )

    assert report.config_count == 2
    assert report.observed_varied_paths == ("dataset.lookback",)


def test_ablation_rejects_undeclared_semantic_difference() -> None:
    with pytest.raises(AblationValidationError, match="data.market"):
        validate_ablation_group(
            [
                {"dataset": {"lookback": 20}, "data": {"market": "csi500"}},
                {"dataset": {"lookback": 60}, "data": {"market": "csi300"}},
            ],
            AblationSpec(name="lookback", varied_paths=("dataset.lookback",)),
        )


def test_ablation_rejects_declared_path_with_no_observed_difference() -> None:
    with pytest.raises(AblationValidationError, match="none differs"):
        validate_ablation_group(
            [{"dataset": {"lookback": 40}}, {"dataset": {"lookback": 40}}],
            AblationSpec(name="lookback", varied_paths=("dataset.lookback",)),
        )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "profiles/daily_alpha158_csi500_2018_2024_h123.yaml",
            "4d8fd8f9e02c594eabe11bfddc5918fefb9bc6e3",
        ),
        (
            "templates/profiles/alphaloop_compatible_flat_csi300_1d.yaml",
            "d5ae299e84fbdcc9d0fb3568be75f0a19f5b2c09",
        ),
        (
            "templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml",
            "d5ae299e84fbdcc9d0fb3568be75f0a19f5b2c09",
        ),
        (
            "templates/experiment/strict_oos_flat_csi300_1d.yaml",
            "f8915b134b1491409141f192e8f50d67e3a7117c",
        ),
        (
            "experiment/daily_alpha158_checkpoint_audit_patchtst_h123.yaml",
            "4d8fd8f9e02c594eabe11bfddc5918fefb9bc6e3",
        ),
        (
            "experiment/daily_alpha158_profile_informer_h123.yaml",
            "4d8fd8f9e02c594eabe11bfddc5918fefb9bc6e3",
        ),
    ],
)
# Internal #466 moved the ClickHouse address out of the contract, so these changed once from
# 09a27c0b / ead9b419 / 41200f6e; they must not move again for any other reason.
def test_reference_opt_in_preserves_historical_profile_digests(name, expected):
    assert resolve_config(ROOT / "configs" / name)["runtime"]["contract_digest"] == expected


# The internal overlay (configs/internal/) is not part of the public repository; where it is
# present, its cache-source configs must keep the digests their recorded runs carry. internal #466 changed
# them once (from 2972eb60 / 3abd1cb8) by moving the ClickHouse address out of the contract.
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "internal/profiles/alphaloop_compatible_flat_csi300_1d.yaml",
            "dd84df9a1b02f1e6146126648fca02e03a652daf",
        ),
        (
            "internal/experiment/alphaloop_compatible_flat_csi300_1d.yaml",
            "dd84df9a1b02f1e6146126648fca02e03a652daf",
        ),
        (
            "internal/experiment/strict_oos_flat_csi300_1d.yaml",
            "92247bd5f8c73b22eca922b0164e5ca1e49560af",
        ),
    ],
)
def test_internal_overlay_keeps_its_historical_digests(name, expected):
    path = ROOT / "configs" / name
    if not path.is_file():
        pytest.skip("internal overlay not present")
    assert resolve_config(path)["runtime"]["contract_digest"] == expected


def _reference_contract(reference, *, enforce=True):
    return {
        "contract": {"name": "reference-identity", "enforce": enforce},
        "eval": {"backtest": {"reference": reference}},
    }


@pytest.mark.parametrize(
    ("reference", "missing"),
    [
        ({"path": "/tmp/reference.csv"}, "sha256"),
        (
            {
                "path": "/tmp/reference.csv",
                "sha256": "a" * 64,
                "instrument_code_map_path": "/tmp/map.csv",
            },
            "instrument_code_map_sha256",
        ),
    ],
)
def test_enforced_reference_requires_content_identity(reference, missing):
    with pytest.raises(ValueError, match=missing):
        validate_contract(_reference_contract(reference))


def test_enforced_reference_checks_inherited_map_identity():
    config = _reference_contract({"path": "/tmp/reference.csv", "sha256": "a" * 64})
    config["reference"] = {"instrument_code_map_path": "/tmp/map.csv"}
    with pytest.raises(ValueError, match="instrument_code_map_sha256"):
        validate_contract(config)


def test_enforced_file_cannot_enable_unpinned_network_mapping():
    config = _reference_contract(
        {"path": "/tmp/reference.csv", "sha256": "a" * 64, "load_instrument_code_map": True}
    )
    with pytest.raises(ValueError, match="unpinned instrument code map"):
        validate_contract(config)


@pytest.mark.parametrize(
    ("location", "identity"),
    [
        ("path", "sha256"),
        ("instrument_code_map_path", "instrument_code_map_sha256"),
        ("highfreq_config_path", "highfreq_connection_sha256"),
    ],
)
def test_reference_contract_uses_content_identity_for_pinned_file_locations(location, identity):
    from copy import deepcopy

    base = _reference_contract({location: "/tmp/first.csv", identity: "a" * 64})
    # A mapping-only source can be used with canonical dataset reads.
    moved = deepcopy(base)
    moved["eval"]["backtest"]["reference"][location] = "/elsewhere/same.csv"
    changed = deepcopy(base)
    changed["eval"]["backtest"]["reference"][identity] = "b" * 64
    uppercase = deepcopy(base)
    uppercase["eval"]["backtest"]["reference"][identity] = "A" * 64
    assert compute_contract_digest(base) == compute_contract_digest(moved)
    assert compute_contract_digest(base) == compute_contract_digest(uppercase)
    assert compute_contract_digest(base) != compute_contract_digest(changed)
    assert base["eval"]["backtest"]["reference"][location] == "/tmp/first.csv"


def test_unpinned_legacy_reference_path_still_affects_contract():
    first = _reference_contract({"path": "/tmp/first.csv"}, enforce=False)
    second = _reference_contract({"path": "/tmp/second.csv"}, enforce=False)
    validate_contract(first)
    assert compute_contract_digest(first) != compute_contract_digest(second)


def test_effective_reference_source_is_bound_in_contract():
    from copy import deepcopy

    base = _reference_contract({})
    base["reference"] = {"dataset_store": "/tmp/store", "load_instrument_code_map": False}
    explicit = deepcopy(base)
    explicit["eval"]["backtest"]["reference"] = {
        "dataset_store": "/tmp/store",
        "load_instrument_code_map": False,
    }
    assert compute_contract_digest(base) == compute_contract_digest(explicit)


@pytest.mark.parametrize(
    ("location", "identity"),
    [
        ("path", "sha256"),
        ("instrument_code_map_path", "instrument_code_map_sha256"),
        ("highfreq_config_path", "highfreq_connection_sha256"),
    ],
)
def test_enforced_profile_allows_only_pinned_reference_relocation(tmp_path, location, identity):
    import yaml

    profile = tmp_path / "profile.yaml"
    config = _reference_contract({location: "/tmp/old.csv", identity: "a" * 64})
    profile.write_text(yaml.safe_dump(config))
    moved = resolve_config(profile, overrides=[f"eval.backtest.reference.{location}=/tmp/new.csv"])
    assert compute_contract_digest(moved) == compute_contract_digest(resolve_config(profile))

    child = tmp_path / "child.yaml"
    child.write_text(
        yaml.safe_dump(
            {
                "extends": ["profile.yaml"],
                "eval": {"backtest": {"reference": {location: "/tmp/new.csv"}}},
            }
        )
    )
    assert compute_contract_digest(resolve_config(child)) == compute_contract_digest(moved)
    with pytest.raises(ConfigLockError, match=identity):
        resolve_config(profile, overrides=[f"eval.backtest.reference.{identity}=" + "b" * 64])

    # A hash is hex: the same digest in upper case is the same pin, a different digest is not.
    for digest, accepted in (("A" * 64, True), ("b" * 64, False)):
        child.write_text(
            yaml.safe_dump(
                {
                    "extends": ["profile.yaml"],
                    "eval": {"backtest": {"reference": {identity: digest}}},
                }
            )
        )
        if accepted:
            resolve_config(child)
        else:
            with pytest.raises(ConfigLockError, match=identity):
                resolve_config(child)


def test_enforced_profile_cannot_drop_reference_input_while_relocating(tmp_path):
    import yaml

    profile = tmp_path / "profile.yaml"
    profile.write_text(
        yaml.safe_dump(_reference_contract({"path": "/tmp/old.csv", "sha256": "a" * 64}))
    )
    with pytest.raises(ValueError, match="sha256 requires path"):
        resolve_config(profile, overrides=["eval.backtest.reference.path=null"])


def test_top_level_clickhouse_fallback_is_in_effective_reference_contract():
    from copy import deepcopy

    base = _reference_contract({})
    base["clickhouse"] = {"host": "first-source", "database": "market"}
    changed = deepcopy(base)
    changed["clickhouse"]["database"] = "different-market"
    assert compute_contract_digest(base) != compute_contract_digest(changed)


def test_profile_allows_relocating_an_inherited_pinned_mapping(tmp_path):
    import yaml

    profile = tmp_path / "profile.yaml"
    config = _reference_contract({"dataset_store": "/tmp/reference-store"})
    config["reference"] = {
        "instrument_code_map_path": "/tmp/original-map.csv",
        "instrument_code_map_sha256": "a" * 64,
    }
    profile.write_text(yaml.safe_dump(config))
    child = tmp_path / "child.yaml"
    child.write_text(
        yaml.safe_dump(
            {
                "extends": ["profile.yaml"],
                "eval": {"backtest": {"reference": {"instrument_code_map_path": "/moved/map.csv"}}},
            }
        )
    )
    baseline = resolve_config(profile)
    relocated = resolve_config(child)
    assert compute_contract_digest(baseline) == compute_contract_digest(relocated)


def test_enforced_profile_locks_consumed_top_level_clickhouse_fallback(tmp_path):
    import yaml

    profile = tmp_path / "profile.yaml"
    config = _reference_contract({})
    config["clickhouse"] = {"host": "data-host", "database": "original"}
    profile.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigLockError, match="clickhouse.database"):
        resolve_config(profile, overrides=["clickhouse.database=changed"])


def test_enforced_inline_mapping_cannot_use_truncated_runtime_object_identity():
    import pandas as pd

    config = _reference_contract(
        {
            "path": "/tmp/reference.csv",
            "sha256": "a" * 64,
            "instrument_code_map": pd.DataFrame(
                {
                    "vendor_code": [f"{430000 + i}.BJ" for i in range(100)],
                    "instrument": [f"{920000 + i}.XBSE" for i in range(100)],
                }
            ),
        }
    )
    with pytest.raises(ValueError, match="JSON-serializable records"):
        validate_contract(config)
    config["eval"]["backtest"]["reference"]["instrument_code_map"] = [
        {"vendor_code": "430017.BJ", "instrument": "920017.XBSE"}
    ]
    validate_contract(config)


def test_top_level_fallback_respects_narrow_profile_locks(tmp_path):
    import yaml

    profile = tmp_path / "profile.yaml"
    config = _reference_contract({})
    config["contract"]["locked_paths"] = ["eval.backtest.reference.clickhouse.database"]
    config["clickhouse"] = {"host": "data-host", "database": "original"}
    profile.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigLockError, match="clickhouse.database"):
        resolve_config(profile, overrides=["clickhouse.database=changed"])
    assert (
        resolve_config(profile, overrides=["clickhouse.host=moved"])["clickhouse"]["host"]
        == "moved"
    )


@pytest.mark.parametrize(
    "records",
    [
        [],
        {},
        {"430017.BJ": "920017.XBSE"},
        [{"vendor_code": "430017.BJ"}],
        [{"vendor_code": None, "instrument": "920017.XBSE"}],
    ],
)
def test_enforced_inline_mapping_rejects_unparseable_records_early(records):
    config = _reference_contract(
        {"path": "/tmp/reference.csv", "sha256": "a" * 64, "instrument_code_map": records}
    )
    with pytest.raises(ValueError, match="nonempty sequence of records"):
        validate_contract(config)


def test_reference_null_legacy_digest_boundaries_remain_unchanged():
    assert compute_contract_digest({}) == compute_contract_digest({"reference": None})
    assert compute_contract_digest({"eval": {"backtest": {}}}) != compute_contract_digest(
        {"eval": {"backtest": {"reference": None}}}
    )


@pytest.mark.spec("SPEC-0009")
@pytest.mark.parametrize("gate", ["legacy_close", "causal_open"])
def test_limit_gate_spelling_has_one_semantic_digest(tmp_path, gate):
    import json
    from copy import deepcopy

    base = {
        "eval": {
            "backtest": {
                "engine": "portfolio_v1",
                "accounting_contract_version": 1,
                "execution": {"limit_gate_mode": gate},
            }
        }
    }
    variant = deepcopy(base)
    variant["eval"]["backtest"]["execution"]["limit_gate_mode"] = f" {gate.upper()} "
    original = deepcopy(variant)
    assert compute_contract_digest(base) == compute_contract_digest(variant)
    assert variant == original
    digests = []
    for index, config in enumerate((base, variant)):
        path = tmp_path / f"gate_{index}.yaml"
        path.write_text(json.dumps(config))
        digests.append(resolve_config(path)["runtime"]["contract_digest"])
    assert digests[0] == digests[1]
    other = deepcopy(base)
    other["eval"]["backtest"]["execution"]["limit_gate_mode"] = (
        "legacy_close" if gate == "causal_open" else "causal_open"
    )
    assert compute_contract_digest(base) != compute_contract_digest(other)
