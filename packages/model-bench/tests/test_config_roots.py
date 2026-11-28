"""``${data_root}`` placeholders in configs (internal #419)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from factor_kernel.config_tree import (
    CONFIG_ROOTS,
    ConfigRootError,
    expand_config_roots,
    load_config_tree_with_roots,
    resolve_config_roots,
)
from factor_kernel.data.config import load_config
from model_bench.core.ablation import AblationDimension, AblationManifest, AblationPlan
from model_bench.core.config import CANONICAL_CONFIG_ROOTS, resolve_config
from model_bench.core.config_contract import ConfigLockError
from model_bench.data.connector import load_connection_config
from repo_env import REPO_ROOT, config_file

# Verifies SPEC-0001; see specs/SPEC-0001-experiment-config.md
pytestmark = pytest.mark.spec("SPEC-0001")

BASE_CONFIG = Path(config_file("config.yaml")).resolve()
ENFORCED_PROFILE = Path(config_file("profiles/daily_alpha158_csi500_2018_2024_h123.yaml")).resolve()
LEGACY_ROOT = CANONICAL_CONFIG_ROOTS["data_root"]
ENV = "ALPHA_KERNEL_DATA_ROOT"


@pytest.fixture(autouse=True)
def _no_root_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # conftest.py sets the test roots for every test; this module controls them itself.
    for root in CONFIG_ROOTS:
        monkeypatch.delenv(root.env_var, raising=False)


def _rootless_base(tmp_path: Path) -> Path:
    """``configs/config.yaml`` with literal paths and without the default root it extends.

    Tests then control exactly which values use the placeholder and whether a root is set.
    """
    path = tmp_path / "_rootless_base.yaml"
    if not path.exists():
        base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
        base.pop("extends", None)
        assert "data_root" not in base.get("paths", {})
        base = expand_config_roots(base, {"data_root": LEGACY_ROOT})
        path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return path


def _write(tmp_path: Path, name: str, body: dict) -> Path:
    path = tmp_path / name
    base = _rootless_base(tmp_path)
    path.write_text(yaml.safe_dump({"extends": [str(base)], **body}), encoding="utf-8")
    return path


def _with_root(root: str) -> dict:
    return {
        "data": {"provider_uri": f"{root}/qlib_data/cn_data"},
        "outputs": {"dataset_path": f"{root}/datasets/x.npz"},
    }


# --- expansion ----------------------------------------------------------------------------------


def test_expansion_replaces_placeholders_in_nested_strings_only() -> None:
    config = {
        "a": "${data_root}/x",
        "b": ["${data_root}/y", 3, None],
        "c": {"d": "${data_root}", "e": 1.5, "f": True},
        "${data_root}": "keys are not expanded",
    }
    expanded = expand_config_roots(config, {"data_root": "/r"})
    assert expanded == {
        "a": "/r/x",
        "b": ["/r/y", 3, None],
        "c": {"d": "/r", "e": 1.5, "f": True},
        "${data_root}": "keys are not expanded",
    }
    assert config["a"] == "${data_root}/x", "expansion must not mutate its input"


def test_unset_root_fails_and_names_the_key_and_every_way_to_set_it() -> None:
    with pytest.raises(ConfigRootError) as excinfo:
        expand_config_roots({"data": {"provider_uri": "${data_root}/q"}}, {"data_root": None})
    message = str(excinfo.value)
    assert "data.provider_uri" in message
    assert "--set paths.data_root=" in message
    assert ENV in message


@pytest.mark.parametrize(
    "value",
    [
        "prefix-${data_root}",
        "file://${data_root}/q",
        "${data_root}suffix",
        "${data_root}/a/${data_root}/b",
        "/abs/${data_root}",
        # unclosed placeholders: alone, and after a valid prefix (must not survive expansion)
        "${data_root",
        "${data_root}/a/${other",
        "${data_root}/a/${",
    ],
)
def test_embedded_placeholders_are_rejected(value: str) -> None:
    # Digests can only map a leading root back to its canonical value, so an embedded root
    # would make the digest machine-dependent; reject it instead.
    with pytest.raises(ConfigRootError, match="may only start the value"):
        expand_config_roots({"data": {"provider_uri": value}}, {"data_root": "/r"})


def test_unknown_placeholder_is_rejected() -> None:
    with pytest.raises(ConfigRootError, match=r"unknown placeholder \$\{dataroot\}"):
        expand_config_roots({"x": ["${dataroot}/q"]}, {"data_root": "/r"})


def test_config_without_placeholders_needs_no_root() -> None:
    config = {"data": {"provider_uri": "/somewhere/q"}}
    assert expand_config_roots(config, {"data_root": None}) == config


# --- where the root comes from -------------------------------------------------------------------


def test_cli_override_beats_environment_beats_config() -> None:
    config = {"paths": {"data_root": "/from/config"}}
    env = {ENV: "/from/env"}
    assert resolve_config_roots(config, environ={})["data_root"] == "/from/config"
    assert resolve_config_roots(config, environ=env)["data_root"] == "/from/env"
    assert (
        resolve_config_roots(config, override_keys=["paths.data_root"], environ=env)["data_root"]
        == "/from/config"
    )
    assert resolve_config_roots({}, environ={})["data_root"] is None


def test_explicit_cli_root_wins_even_when_null() -> None:
    env = {ENV: "/from/env"}
    for value in (None, "", "  "):
        with pytest.raises(ConfigRootError, match="--set paths.data_root"):
            resolve_config_roots(
                {"paths": {"data_root": value}}, override_keys=["paths.data_root"], environ=env
            )


def test_cli_null_root_is_not_silently_replaced_by_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV, "/from/env")
    path = _write(tmp_path, "placeholder.yaml", _with_root("${data_root}"))
    with pytest.raises(ConfigRootError, match="--set paths.data_root"):
        resolve_config(path, overrides=["paths.data_root=null"])


def test_every_root_has_a_canonical_digest_value() -> None:
    # A root registered without a canonical value would only fail once a config used it.
    assert {root.name for root in CONFIG_ROOTS} == set(CANONICAL_CONFIG_ROOTS)


def test_root_must_be_absolute_and_is_normalized(tmp_path: Path) -> None:
    with pytest.raises(ConfigRootError, match="absolute"):
        resolve_config_roots({"paths": {"data_root": "relative/dir"}}, environ={})
    for value in ("${data_root}/x", "/x/${data_root"):
        with pytest.raises(ConfigRootError, match="placeholder"):
            resolve_config_roots({"paths": {"data_root": value}}, environ={})
    root = resolve_config_roots({}, environ={ENV: f"{tmp_path}/"})["data_root"]
    assert root == str(tmp_path)
    home = resolve_config_roots({}, environ={ENV: "~/data"})["data_root"]
    assert home == str(Path("~/data").expanduser())


# --- resolve_config and digests ------------------------------------------------------------------


def test_placeholder_config_digests_like_the_literal_server_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    literal = resolve_config(_write(tmp_path, "literal.yaml", _with_root(LEGACY_ROOT)))
    monkeypatch.setenv(ENV, str(tmp_path / "local"))
    placeholder = resolve_config(_write(tmp_path, "placeholder.yaml", _with_root("${data_root}")))

    assert placeholder["data"]["provider_uri"] == f"{tmp_path}/local/qlib_data/cn_data"
    assert placeholder["outputs"]["dataset_path"] == f"{tmp_path}/local/datasets/x.npz"
    assert placeholder["runtime"]["config_roots"] == {"data_root": str(tmp_path / "local")}
    for key in ("contract_digest", "config_digest"):
        assert placeholder["runtime"][key] == literal["runtime"][key]


def test_unclosed_placeholder_after_a_valid_prefix_never_reaches_the_resolved_config(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, "unclosed.yaml", {"data": {"provider_uri": "${data_root}/a/${other"}})
    with pytest.raises(ConfigRootError, match="data.provider_uri"):
        resolve_config(path, overrides=["paths.data_root=/mnt/a"])


def test_embedded_placeholder_fails_resolution_on_every_root(tmp_path: Path) -> None:
    path = _write(tmp_path, "embedded.yaml", {"data": {"provider_uri": "file://${data_root}/q"}})
    for root in ("/mnt/a", "/mnt/b"):
        with pytest.raises(ConfigRootError, match="data.provider_uri"):
            resolve_config(path, overrides=[f"paths.data_root={root}"])


def test_digest_does_not_depend_on_the_machine_root(tmp_path: Path) -> None:
    path = _write(tmp_path, "placeholder.yaml", _with_root("${data_root}"))
    first = resolve_config(path, overrides=["paths.data_root=/mnt/a"])
    second = resolve_config(path, overrides=["paths.data_root=/mnt/b"])
    assert first["data"]["provider_uri"] != second["data"]["provider_uri"]
    for key in ("contract_digest", "config_digest"):
        assert first["runtime"][key] == second["runtime"][key]


def test_declaring_the_root_in_a_config_does_not_change_the_digest(tmp_path: Path) -> None:
    without = resolve_config(_write(tmp_path, "a.yaml", _with_root(LEGACY_ROOT)))
    declared = resolve_config(
        _write(tmp_path, "b.yaml", {**_with_root("${data_root}"), "paths": {"data_root": "/x"}})
    )
    assert declared["paths"]["data_root"] == "/x"
    for key in ("contract_digest", "config_digest"):
        assert declared["runtime"][key] == without["runtime"][key]


def test_literal_paths_still_count_in_the_digest(tmp_path: Path) -> None:
    server = resolve_config(_write(tmp_path, "a.yaml", _with_root(LEGACY_ROOT)))
    elsewhere = resolve_config(_write(tmp_path, "b.yaml", _with_root("/elsewhere")))
    assert server["runtime"]["contract_digest"] != elsewhere["runtime"]["contract_digest"]
    assert "config_roots" not in elsewhere["runtime"]


def test_resolve_config_fails_when_the_root_is_unset(tmp_path: Path) -> None:
    path = _write(tmp_path, "placeholder.yaml", _with_root("${data_root}"))
    with pytest.raises(ConfigRootError, match="data.provider_uri"):
        resolve_config(path)


def test_checked_in_configs_need_a_root_and_digest_the_same_under_any(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No checked-in default (internal #410): without a root the base config does not resolve.
    with pytest.raises(ConfigRootError, match=r"\$\{data_root\}"):
        resolve_config(BASE_CONFIG)
    monkeypatch.setenv(ENV, "/mnt/a")
    first = resolve_config(BASE_CONFIG)
    assert first["data"]["provider_uri"] == "/mnt/a/qlib_data/cn_data"
    assert first["paths"]["shared_data_root"] == "/mnt/a"
    assert "data_root" not in first["paths"]
    monkeypatch.setenv(ENV, "/mnt/b")
    second = resolve_config(BASE_CONFIG)
    for key in ("contract_digest", "config_digest"):
        assert first["runtime"][key] == second["runtime"][key]


def _checked_in_configs() -> list[Path]:
    root = Path(config_file("."))
    local = root / "local"
    return sorted(
        path for path in root.rglob("*.yaml") if local not in path.parents and path.is_file()
    )


def _strings(node, where=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, f"{where}.{key}" if where else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _strings(value, f"{where}[{index}]")
    elif isinstance(node, str):
        yield where, node


def _root_offenders(tree: dict) -> list[str]:
    """Checked-in values that pin a machine: a declared root, or a literal ``/shared`` path."""
    offenders = []
    for root in CONFIG_ROOTS:
        section, key = root.config_key.split(".")
        if isinstance(tree.get(section), dict) and key in tree[section]:
            offenders.append(root.config_key)
    offenders += [where for where, value in _strings(tree) if value.startswith("/shared")]
    return offenders


def test_checked_in_configs_declare_no_root_and_no_server_path() -> None:
    """Roots come from the user (--set, environment, a local overlay), never from the repo.

    A checked-in ``paths.data_root`` would silently send every user to one machine's
    directory, and a literal ``/shared/...`` value is that same path without the placeholder.
    """
    configs = _checked_in_configs()
    assert len(configs) > 100
    offenders = {
        path.name: found
        for path in configs
        if (found := _root_offenders(yaml.safe_load(path.read_text(encoding="utf-8")) or {}))
    }
    assert offenders == {}


def test_root_offender_check_catches_both_forms() -> None:
    tree = {
        "paths": {"data_root": "/x", "raw_dir": "${data_root}/raw"},
        "data": {"provider_uri": "/shared/q", "sources": ["${factor_root}/a", "/shared/b"]},
    }
    assert _root_offenders(tree) == ["paths.data_root", "data.provider_uri", "data.sources[1]"]
    assert _root_offenders({"paths": {"factor_root": "/f"}}) == ["paths.factor_root"]
    assert _root_offenders({"paths": {"raw_dir": "${data_root}/raw"}}) == []


def test_override_value_may_use_the_placeholder(tmp_path: Path) -> None:
    path = _write(tmp_path, "literal.yaml", _with_root(LEGACY_ROOT))
    resolved = resolve_config(
        path,
        overrides=["paths.data_root=/mnt/a", "outputs.report_path=${data_root}/reports/r.txt"],
    )
    assert resolved["outputs"]["report_path"] == "/mnt/a/reports/r.txt"


# --- the loaders that bypass resolve_config --------------------------------------------------------


def test_data_only_and_connection_loaders_expand_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, "placeholder.yaml", _with_root("${data_root}"))
    with pytest.raises(ConfigRootError):
        load_config(str(path))
    monkeypatch.setenv(ENV, "/mnt/a")
    assert load_config(str(path))["data"]["provider_uri"] == "/mnt/a/qlib_data/cn_data"
    assert load_connection_config(path)["outputs"]["dataset_path"] == "/mnt/a/datasets/x.npz"
    assert load_config_tree_with_roots(path, environ={ENV: "/mnt/b"})["data"]["provider_uri"] == (
        "/mnt/b/qlib_data/cn_data"
    )


# --- two roots sharing a directory -----------------------------------------------------------------
#
# Digests map every expanded path back to its root. Two roots set to one directory, or one inside
# the other, cannot be told apart by the path, so each value is mapped by the placeholder it was
# written with (``runtime.config_root_sources``), not by its prefix (internal #442 review).

FACTOR_ENV = "ALPHA_KERNEL_FACTOR_ROOT"
FACTOR_CANONICAL = CANONICAL_CONFIG_ROOTS["factor_root"]

# (data_root, factor_root): separate, equal, factor inside data, data inside factor.
ROOT_LAYOUTS = [
    ("/mnt/d", "/mnt/f"),
    ("/mnt/root", "/mnt/root"),
    ("/mnt/root", "/mnt/root/factors"),
    ("/mnt/root/data", "/mnt/root"),
]


def _two_root_body() -> dict:
    return {
        "data": {
            "provider_uri": "${data_root}/qlib_data/cn_data",
            # Under ${data_root} but spelled like the nested factor root of the third layout.
            "factors_csv": "${data_root}/factors/library.csv",
            "source_feature_panel_path": "${factor_root}/runs/r/panel.parquet",
        },
        "outputs": {"dataset_path": "${data_root}/datasets/x.npz"},
    }


@pytest.mark.parametrize(("data_root", "factor_root"), ROOT_LAYOUTS)
def test_overlapping_roots_digest_like_separate_ones(
    tmp_path: Path, data_root: str, factor_root: str
) -> None:
    path = _write(tmp_path, "two_roots.yaml", _two_root_body())

    def resolved(data: str, factor: str) -> dict:
        return resolve_config(
            path, overrides=[f"paths.data_root={data}", f"paths.factor_root={factor}"]
        )

    separate = resolved(*ROOT_LAYOUTS[0])
    layout = resolved(data_root, factor_root)
    assert layout["data"]["source_feature_panel_path"] == f"{factor_root}/runs/r/panel.parquet"
    assert layout["runtime"]["config_root_sources"]["data.factors_csv"] == "data_root"
    for key in ("contract_digest", "config_digest"):
        assert layout["runtime"][key] == separate["runtime"][key]


def test_digest_view_maps_each_value_by_its_recorded_root() -> None:
    from model_bench.core.config_contract import digest_view

    config = {
        "runtime": {
            "config_roots": {"data_root": "/r", "factor_root": "/r"},
            "config_root_sources": {"data.a": "data_root", "data.b[0]": "factor_root"},
        },
        "data": {"a": "/r/x", "b": ["/r/y"], "literal": "/r/z", "c": "/elsewhere"},
    }
    view = digest_view(config)
    assert view["data"] == {
        "a": f"{LEGACY_ROOT}/x",
        "b": [f"{FACTOR_CANONICAL}/y"],
        # No recorded source: the prefix decides, and equal roots go to the first one.
        "literal": f"{LEGACY_ROOT}/z",
        "c": "/elsewhere",
    }
    # A value replaced after expansion (an ablation assignment) no longer under its recorded
    # root falls back to the prefix rather than being forced onto the wrong root.
    config["runtime"]["config_root_sources"]["data.c"] = "factor_root"
    assert digest_view(config)["data"]["c"] == "/elsewhere"


def test_root_sources_stay_out_of_the_digest(tmp_path: Path) -> None:
    from model_bench.core.config import compute_config_digest

    resolved = resolve_config(
        _write(tmp_path, "two_roots.yaml", _two_root_body()),
        overrides=["paths.data_root=/mnt/d", "paths.factor_root=/mnt/f"],
    )
    relabelled = {**resolved, "runtime": {**resolved["runtime"], "config_root_sources": {}}}
    # Separate roots: the record changes nothing, so dropping it must not move the digest.
    assert compute_config_digest(relabelled) == compute_config_digest(resolved)


# --- enforced profiles and ablation ----------------------------------------------------------------


def _placeholder_profile(tmp_path: Path) -> Path:
    """A copy of an enforced profile whose server paths are written with ``${data_root}``."""
    layer = yaml.safe_load(ENFORCED_PROFILE.read_text(encoding="utf-8"))
    layer["extends"] = [str((ENFORCED_PROFILE.parent / ref).resolve()) for ref in layer["extends"]]

    def rewrite(node):
        if isinstance(node, dict):
            return {key: rewrite(value) for key, value in node.items()}
        if isinstance(node, str) and node.startswith(LEGACY_ROOT + "/"):
            return "${data_root}" + node[len(LEGACY_ROOT) :]
        return node

    layer = rewrite(layer)
    # A locked contract field (``data`` is in CONTRACT_SECTIONS) written with the placeholder.
    layer.setdefault("data", {})["provider_uri"] = "${data_root}/qlib_data/cn_data"
    path = tmp_path / "profiles" / "placeholder_profile.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(layer), encoding="utf-8")
    return path


def _child(tmp_path: Path, profile: Path, name: str, body: dict | None = None) -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump({"extends": [str(profile)], "experiment": {"name": name}, **(body or {})}),
        encoding="utf-8",
    )
    return path


def test_child_of_a_placeholder_enforced_profile_passes_the_lock_check(tmp_path: Path) -> None:
    child = _child(tmp_path, _placeholder_profile(tmp_path), "child")
    first = resolve_config(child, overrides=["paths.data_root=/mnt/a"])
    second = resolve_config(child, overrides=["paths.data_root=/mnt/b"])
    assert first["data"]["provider_uri"] == "/mnt/a/qlib_data/cn_data"
    for key in ("contract_digest", "config_digest"):
        assert first["runtime"][key] == second["runtime"][key]


def test_child_still_cannot_change_a_locked_placeholder_field(tmp_path: Path) -> None:
    child = _child(
        tmp_path,
        _placeholder_profile(tmp_path),
        "child",
        {"data": {"provider_uri": "${data_root}/qlib_data/other"}},
    )
    with pytest.raises(ConfigLockError, match="data.provider_uri"):
        resolve_config(child, overrides=["paths.data_root=/mnt/a"])


def _ablation(base: Path, fixed_overrides: tuple[str, ...]) -> AblationPlan:
    return AblationPlan(
        name="lookback",
        base_config=base,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=({"dataset.lookback": 20}, {"dataset.lookback": 60}),
            ),
        ),
        fixed_overrides=fixed_overrides,
    )


def test_ablation_digests_do_not_depend_on_the_machine_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The same plan on two machines: the root comes from the environment, not the plan (a
    # fixed override is part of the plan and so of its run ids).
    child = _child(tmp_path, _placeholder_profile(tmp_path), "child")
    monkeypatch.setenv(ENV, "/mnt/a")
    first = _ablation(child, ()).materialize()
    monkeypatch.setenv(ENV, "/mnt/b")
    second = _ablation(child, ()).materialize()
    assert first.plan_digest == second.plan_digest

    assert first.common_contract_digest == second.common_contract_digest
    assert [run.contract_digest for run in first.runs] == [
        run.contract_digest for run in second.runs
    ]
    assert [run.config_digest for run in first.runs] == [run.config_digest for run in second.runs]
    assert {run.resolved_config["data"]["provider_uri"] for run in first.runs} == {
        "/mnt/a/qlib_data/cn_data"
    }


def test_materialized_ablation_reloads_under_a_non_canonical_root(tmp_path: Path) -> None:
    # Reloading recomputes both digests from the written resolved configs (already expanded).
    child = _child(tmp_path, _placeholder_profile(tmp_path), "child")
    out = tmp_path / "ablation"
    written = _ablation(child, ("paths.data_root=/mnt/a",)).materialize(out)
    reloaded = AblationManifest.from_json(out / "manifest.json")
    assert [run.config_digest for run in reloaded.runs] == [
        run.config_digest for run in written.runs
    ]


def test_ablation_assignment_may_use_the_placeholder(tmp_path: Path) -> None:
    child = _child(tmp_path, _placeholder_profile(tmp_path), "child")
    plan = AblationPlan(
        name="provider",
        base_config=child,
        dimensions=(
            AblationDimension(
                name="provider",
                values=(
                    {"data.provider_uri": "${data_root}/qlib_a"},
                    {"data.provider_uri": "${data_root}/qlib_b"},
                ),
            ),
        ),
        fixed_overrides=("paths.data_root=/mnt/a",),
    )
    uris = {run.resolved_config["data"]["provider_uri"] for run in plan.materialize().runs}
    assert uris == {"/mnt/a/qlib_data/cn_data", "/mnt/a/qlib_a", "/mnt/a/qlib_b"}


def test_ablation_assignment_placeholder_keeps_its_root_when_roots_are_equal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Roots come from the environment: fixed overrides are part of the plan and its run ids.
    child = _child(tmp_path, _placeholder_profile(tmp_path), "child")

    def runs(data: str, factor: str, out: Path | None = None):
        monkeypatch.setenv(ENV, data)
        monkeypatch.setenv(FACTOR_ENV, factor)
        plan = AblationPlan(
            name="source",
            base_config=child,
            dimensions=(
                AblationDimension(
                    name="source",
                    values=(
                        {"data.provider_uri": "${factor_root}/qlib_a"},
                        {"data.provider_uri": "${factor_root}/qlib_b"},
                    ),
                ),
            ),
        )
        return plan.materialize(out).runs

    separate = runs("/mnt/d", "/mnt/f")
    equal = runs("/mnt/root", "/mnt/root")
    assert {run.resolved_config["data"]["provider_uri"] for run in equal} >= {"/mnt/root/qlib_a"}
    assert [run.config_digest for run in equal] == [run.config_digest for run in separate]
    # Reloading recomputes the digests from the written (expanded) resolved configs.
    out = tmp_path / "equal"
    written = runs("/mnt/root", "/mnt/root", out)
    reloaded = AblationManifest.from_json(out / "manifest.json")
    assert [run.config_digest for run in reloaded.runs] == [run.config_digest for run in written]


def test_ablation_literal_assignment_drops_the_stale_root_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The base writes data.provider_uri under ${data_root}; with factor_root nested inside
    # data_root, a literal value under the factor root is under both. Its old record must go,
    # so the prefix rule (longest root first) maps it, like the placeholder spelling (internal #444).
    from model_bench.core.config_contract import digest_view

    monkeypatch.setenv(ENV, "/r")
    monkeypatch.setenv(FACTOR_ENV, "/r/f")
    child = _child(tmp_path, _placeholder_profile(tmp_path), "child")
    plan = AblationPlan(
        name="provider",
        base_config=child,
        dimensions=(
            AblationDimension(
                name="provider",
                values=(
                    {"data.provider_uri": "/r/f/new"},
                    {"data.provider_uri": "${factor_root}/new"},
                ),
            ),
        ),
    )
    runs = {run.label: run.resolved_config for run in plan.materialize().runs}
    sources = {
        label: config["runtime"]["config_root_sources"].get("data.provider_uri")
        for label, config in runs.items()
    }
    assert sources == {"baseline": "data_root", "provider[1]": None, "provider[2]": "factor_root"}
    # The literal and the placeholder spelling expand to the same path and digest alike.
    for label in ("provider[1]", "provider[2]"):
        assert runs[label]["data"]["provider_uri"] == "/r/f/new"
        assert digest_view(runs[label])["data"]["provider_uri"] == f"{FACTOR_CANONICAL}/new"


def test_namespaced_ablation_outputs_drop_their_root_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Materializing moves outputs.* to a literal path under the run directory; here that
    # directory is inside the factor root, which is nested inside the data root.
    from model_bench.core.config_contract import digest_view

    out = tmp_path / "f" / "ablation"
    monkeypatch.setenv(ENV, str(tmp_path))
    monkeypatch.setenv(FACTOR_ENV, str(tmp_path / "f"))
    child = _child(
        tmp_path,
        _placeholder_profile(tmp_path),
        "child",
        {"outputs": {"dataset_path": "${data_root}/datasets/x.npz"}},
    )
    run = _ablation(child, ()).materialize(out).runs[0]
    assert run.resolved_config["outputs"]["dataset_path"].startswith(str(out))
    assert "outputs.dataset_path" not in run.resolved_config["runtime"].get(
        "config_root_sources", {}
    )
    assert digest_view(run.resolved_config)["outputs"]["dataset_path"].startswith(
        f"{FACTOR_CANONICAL}/ablation/"
    )


def test_forgetting_root_sources_covers_the_path_and_everything_below_it() -> None:
    from model_bench.core.ablation import _forget_root_sources

    config = {
        "runtime": {
            "config_root_sources": {
                "data": "data_root",
                "data.a": "data_root",
                "data.b.c": "factor_root",
                "data.l[0]": "data_root",
                "data_x": "data_root",
                "outputs.p": "data_root",
            }
        }
    }
    # A list assigned as a whole takes its items' records with it.
    _forget_root_sources(config, ["data.l"])
    assert "data.l[0]" not in config["runtime"]["config_root_sources"]
    assert "data.a" in config["runtime"]["config_root_sources"]
    _forget_root_sources(config, ["data"])
    # A sibling sharing the prefix (``data_x``) is not below ``data``.
    assert config["runtime"]["config_root_sources"] == {
        "data_x": "data_root",
        "outputs.p": "data_root",
    }
    _forget_root_sources(config, ["data_x", "outputs"])
    assert "config_root_sources" not in config["runtime"]


def test_digest_view_treats_paths_under_the_root_as_root_relative() -> None:
    from model_bench.core.config_contract import digest_view

    config = {
        "runtime": {"config_roots": {"data_root": "/mnt/a"}},
        "paths": {"data_root": "/mnt/a", "shared_data_root": "/mnt/a"},
        "data": {"provider_uri": "/mnt/a/q", "other": "/mnt/ab/q", "far": "/elsewhere"},
    }
    view = digest_view(config)
    assert "data_root" not in view["paths"]
    assert view["paths"]["shared_data_root"] == LEGACY_ROOT
    assert view["data"] == {
        "provider_uri": f"{LEGACY_ROOT}/q",
        "other": "/mnt/ab/q",
        "far": "/elsewhere",
    }
    assert config["data"]["provider_uri"] == "/mnt/a/q", "digest_view must not mutate"


def test_a_section_holding_only_the_root_digests_like_no_section() -> None:
    """A fragment extending only ``defaults/paths/data_root.yaml`` keeps its old digests."""
    from model_bench.core.config import compute_config_digest
    from model_bench.core.config_contract import digest_view

    data = {"data": {"provider_uri": f"{LEGACY_ROOT}/q"}}
    declared = {"paths": {"data_root": LEGACY_ROOT}, **data}
    assert digest_view(declared) == data
    assert compute_config_digest(declared) == compute_config_digest(data)
    assert declared["paths"] == {"data_root": LEGACY_ROOT}, "digest_view must not mutate"
    # Only the section the drop emptied goes; other keys and a section written empty stay.
    assert digest_view({"paths": {"data_root": "/r", "raw_dir": "/x"}}) == {
        "paths": {"raw_dir": "/x"}
    }
    assert digest_view({"paths": {}, **data}) == {"paths": {}, **data}


def test_filesystem_root_is_rejected_as_a_data_root() -> None:
    with pytest.raises(ConfigRootError, match="filesystem root"):
        resolve_config_roots({}, environ={ENV: "/"})


# --- defaults under the root (code fallbacks that used to be server paths) -----------------------


def test_config_root_path_prefers_the_root_resolve_config_recorded() -> None:
    from factor_kernel.config_tree import config_root_path

    recorded = {"runtime": {"config_roots": {"data_root": "/rec"}}, "paths": {"data_root": "/cfg"}}
    assert config_root_path(recorded, "reports", what="x", environ={ENV: "/env"}) == "/rec/reports"
    # Without a recorded root the lookup order applies: environment, then the config key.
    unrecorded = {"paths": {"data_root": "/cfg"}}
    assert config_root_path(unrecorded, "a", "b", what="x", environ={ENV: "/env"}) == "/env/a/b"
    assert config_root_path(unrecorded, "a", what="x", environ={}) == "/cfg/a"
    with pytest.raises(ConfigRootError, match=r"paths\.report_dir is not set"):
        config_root_path({}, "reports", what="paths.report_dir", environ={})


def test_environment_root_path_reads_only_the_environment() -> None:
    from factor_kernel.config_tree import environment_root_path

    assert environment_root_path("q", "cn", what="--x", environ={ENV: "/mnt/a/"}) == Path(
        "/mnt/a/q/cn"
    )
    with pytest.raises(ConfigRootError, match="--x was not given"):
        environment_root_path("q", what="--x", environ={})
    with pytest.raises(ConfigRootError, match="absolute"):
        environment_root_path("q", what="--x", environ={ENV: "relative/dir"})


def test_cli_root_defaults_fill_only_flags_left_out() -> None:
    import argparse

    from factor_kernel.config_tree import apply_root_defaults

    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-uri", default=None)
    parser.add_argument("--output-root", default=None)
    defaults = {"--provider-uri": ("qlib_data", "cn_data"), "--output-root": ("runs",)}
    args = apply_root_defaults(
        parser, parser.parse_args(["--output-root", "/explicit"]), defaults, environ={ENV: "/r"}
    )
    assert (args.provider_uri, args.output_root) == ("/r/qlib_data/cn_data", "/explicit")
    with pytest.raises(SystemExit):
        apply_root_defaults(parser, parser.parse_args([]), defaults, environ={})


@pytest.mark.parametrize(
    "module",
    [
        "factor_kernel.factors.eval.label_check",
        "factor_kernel.factors.eval.reference_compare",
        "factor_kernel.factors.backtest.portfolio_compare",
    ],
)
def test_kernel_clis_default_under_the_data_root(
    module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import sys

    parse = importlib.import_module(module)._parse_args
    argv = [module, "--source-run", "/runs/x"] if module.endswith("portfolio_compare") else [module]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        parse()
    monkeypatch.setenv(ENV, "/mnt/a")
    args = parse()
    assert args.execution_panel_path == "/mnt/a/features/alpha158_csi300_portfolio_v1.parquet"
    assert args.output_root.startswith("/mnt/a/factors/runs/")


def test_data_only_auto_paths_default_under_the_root(monkeypatch: pytest.MonkeyPatch) -> None:
    from factor_kernel.data.config import apply_market_output_paths

    config = {"outputs": {"auto_paths": True}, "data": {"market": "csi300"}, "paths": {}}
    with pytest.raises(ConfigRootError, match=r"paths\.feature_dir"):
        apply_market_output_paths(config)
    monkeypatch.setenv(ENV, "/mnt/a")
    outputs = apply_market_output_paths(config)["outputs"]
    assert outputs["feature_panel_path"].startswith("/mnt/a/features/")
    assert outputs["dataset_path"].startswith("/mnt/a/datasets/")
    assert outputs["report_path"].startswith("/mnt/a/reports/")


def test_factor_library_root_defaults_under_the_root(monkeypatch: pytest.MonkeyPatch) -> None:
    from factor_kernel.data.factor_library import resolve_library_root

    assert resolve_library_root({"paths": {"shared_data_root": "/s"}}) == Path("/s/factor_library")
    with pytest.raises(ConfigRootError, match="factor_library.root_dir"):
        resolve_library_root({"paths": {}})
    monkeypatch.setenv(ENV, "/mnt/a")
    assert resolve_library_root({"paths": {}}) == Path("/mnt/a/factor_library")


def test_kronos_models_root_follows_the_resolved_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from model_bench.training.config import (
        _validate_kronos_train_config,
        resolve_train_defaults,
    )

    monkeypatch.setenv(ENV, "/mnt/b")
    path = _write(tmp_path, "placeholder.yaml", _with_root("${data_root}"))
    resolved = resolve_config(path, overrides=["paths.data_root=/mnt/a"])
    kronos = resolve_train_defaults(resolved)["train"]["kronos"]
    # The --set root resolve_config recorded wins over the environment.
    assert kronos["models_root"] == "/mnt/a/models"

    monkeypatch.delenv(ENV)
    no_root = resolve_train_defaults({"train": {}})
    assert no_root["train"]["kronos"]["models_root"] is None
    base = {"train": {"kronos": {**no_root["train"]["kronos"], "batch_size": 8}}}
    base["outputs"] = {"feature_panel_path": "/p.parquet"}
    with pytest.raises(ValueError, match=r"train\.kronos\.models_root is not set"):
        _validate_kronos_train_config(base)
    base["train"]["kronos"].update(model_path="/m", tokenizer_path="/t")
    _validate_kronos_train_config(base)


def test_agent149_explicit_mother_panel_needs_no_root(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    script = (REPO_ROOT / "scripts/build_agent149_panel.py").resolve()
    spec = importlib.util.spec_from_file_location("build_agent149_panel", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    resolve = module.resolve_mother_panel_paths

    # An explicit mother panel and no root: use the explicit file, nothing to rebuild from.
    explicit = {"agent20": {"mother_panel_path": "/p/mother.parquet"}}
    assert resolve(explicit) == (None, Path("/p/mother.parquet"))
    # No explicit path and no root: the default lives under the root, so this still fails.
    with pytest.raises(ConfigRootError, match="agent20.mother_panel_path"):
        resolve({"agent20": {}})

    monkeypatch.setenv(ENV, "/mnt/a")
    full = Path("/mnt/a/features/alpha158_csi300_portfolio_v1.parquet")
    assert resolve({"agent20": {}}) == (full, full)
    assert resolve(explicit) == (full, Path("/p/mother.parquet"))


@pytest.mark.parametrize(
    "experiment", ["alphaloop_compatible_flat_csi300_1d", "strict_oos_flat_csi300_1d"]
)
def test_cache_source_profiles_digest_the_same_under_any_factor_root(
    experiment: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = config_file(f"templates/experiment/{experiment}.yaml")
    digests = []
    for data_root, factor_root in [("/mnt/data", "/mnt/a"), ("/mnt/data", "/mnt/b"), *ROOT_LAYOUTS]:
        monkeypatch.setenv(ENV, data_root)
        monkeypatch.setenv("ALPHA_KERNEL_FACTOR_ROOT", factor_root)
        resolved = resolve_config(path)
        assert resolved["data"]["source_feature_panel_path"].startswith(f"{factor_root}/runs/")
        assert resolved["runtime"]["config_roots"]["factor_root"] == factor_root
        digests.append(
            (resolved["runtime"]["contract_digest"], resolved["runtime"]["config_digest"])
        )
    assert len(set(digests)) == 1
    monkeypatch.delenv("ALPHA_KERNEL_FACTOR_ROOT")
    with pytest.raises(ConfigRootError, match="factor_root"):
        resolve_config(path)
