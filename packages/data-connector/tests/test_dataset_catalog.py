"""Enforcement for the canonical dataset catalog (SPEC-0008).

The catalog is a contract shared with the producing side, so these tests guard
the two ways it can silently rot: the YAML drifting from what the parser
accepts, and the readable copy drifting from the YAML.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from data_connector.catalog import catalog_path, get_dataset_spec, list_datasets, load_catalog
from data_connector.catalog.catalog_doc import render_dataset_catalog_markdown
from data_connector.catalog.spec import DatasetCatalog, DatasetSpec

GENERATED_DIR = Path(__file__).resolve().parents[3] / "docs/generated"


@pytest.fixture(scope="module")
def catalog() -> DatasetCatalog:
    return load_catalog()


def _payload() -> dict:
    return yaml.safe_load(catalog_path().read_text(encoding="utf-8"))


@pytest.mark.spec("SPEC-0008")
def test_packaged_catalog_parses_and_declares_the_p0_datasets(catalog: DatasetCatalog) -> None:
    """The catalog ships inside the package so producers and consumers resolve
    the same file, and it declares the three datasets P0 committed to."""
    assert catalog_path().is_file()
    assert set(catalog.names) >= {"reference_status", "industry_membership", "float_market_cap"}
    assert catalog.catalog_version == "1.0.0"


@pytest.mark.spec("SPEC-0008")
def test_conventions_are_declared_once_for_every_dataset(catalog: DatasetCatalog) -> None:
    """Timezone, symbol format and index are catalog-wide, so a consumer never
    has to ask which convention a particular dataset follows."""
    conventions = catalog.conventions
    assert conventions.index == ("datetime", "instrument")
    assert conventions.symbol_format == "qlib"
    assert conventions.timezone == "Asia/Shanghai"
    assert conventions.timezone_storage == "naive"


@pytest.mark.spec("SPEC-0008")
def test_industry_membership_is_interval_typed_not_snapshot() -> None:
    """PIT industry membership must be stored as intervals: a daily snapshot
    back-filled with today's classification is the look-ahead defect this
    dataset exists to prevent, so the contract forbids it structurally."""
    spec = get_dataset_spec("industry_membership")
    assert spec.temporal_semantics == "interval"
    assert spec.point_in_time is True
    assert spec.interval is not None
    assert spec.interval.start_column == "valid_from"
    assert spec.interval.end_column == "valid_to"
    assert spec.interval.end_inclusive is False
    assert spec.column("valid_to").nullable is True
    # Source-agnostic by construction: a snapshot-only provider lands as
    # snapshot_diff rows with a censored start instead of a different shape.
    assert {"taxonomy", "derivation", "from_censored", "source"} <= set(spec.column_names)
    assert spec.column("from_censored").dtype == "bool"


@pytest.mark.spec("SPEC-0008")
def test_uningested_datasets_are_marked_planned_not_silently_missing() -> None:
    """A dataset whose source does not exist yet must say so, so a consumer
    fails with 'not ingested' instead of an empty frame. Every P0 dataset is
    ingested now, so the rule is exercised on a copy with one source demoted."""
    for name in ("reference_status", "industry_membership", "float_market_cap"):
        assert get_dataset_spec(name).is_available is True
    payload = _payload()
    target = next(item for item in payload["datasets"] if item["name"] == "float_market_cap")
    for source in target["sources"]:
        source["status"] = "planned"
    demoted = DatasetCatalog.from_mapping(payload)
    assert demoted.dataset("float_market_cap").is_available is False


@pytest.mark.spec("SPEC-0008")
def test_reference_status_records_its_real_coverage_gap() -> None:
    """The warehouse daily-status table starts 2007-01-04; the catalog records that
    because the failure mode downstream is an unrelated join error."""
    coverage = get_dataset_spec("reference_status").known_coverage
    assert coverage.start == "2007-01-04"
    assert coverage.note.strip()
    assert get_dataset_spec("daily_bar").known_coverage.start == "2008-01-02"
    assert get_dataset_spec("adjustment_factor").known_coverage.start == "2008-01-02"
    assert get_dataset_spec("float_market_cap").known_coverage.start == "2008-01-02"


@pytest.mark.spec("SPEC-0008")
def test_unknown_keys_are_rejected() -> None:
    """A typo that parses is a contract both sides silently disagree about."""
    payload = _payload()
    payload["datasets"][0]["retention_policy"] = "forever"
    with pytest.raises(ValueError, match="unknown key"):
        DatasetCatalog.from_mapping(payload)


@pytest.mark.spec("SPEC-0008")
def test_interval_semantics_and_interval_block_must_agree() -> None:
    """An interval dataset without bounds is unusable; bounds on a snapshot
    dataset mean the author picked the wrong semantics."""
    payload = _payload()
    industry = next(item for item in payload["datasets"] if item["name"] == "industry_membership")
    without_bounds = copy.deepcopy(payload)
    target = next(
        item for item in without_bounds["datasets"] if item["name"] == "industry_membership"
    )
    target.pop("interval")
    with pytest.raises(ValueError, match="requires an 'interval' block"):
        DatasetCatalog.from_mapping(without_bounds)

    mislabelled = copy.deepcopy(payload)
    target = next(item for item in mislabelled["datasets"] if item["name"] == "industry_membership")
    target["temporal_semantics"] = "snapshot"
    with pytest.raises(ValueError, match="only valid when temporal_semantics"):
        DatasetCatalog.from_mapping(mislabelled)

    dangling = copy.deepcopy(payload)
    target = next(item for item in dangling["datasets"] if item["name"] == "industry_membership")
    target["interval"]["start_column"] = "not_a_column"
    with pytest.raises(ValueError, match="are not declared"):
        DatasetCatalog.from_mapping(dangling)

    assert industry["interval"]["end_inclusive"] is False


@pytest.mark.spec("SPEC-0008")
def test_snapshot_datasets_must_carry_the_index_columns() -> None:
    payload = _payload()
    target = next(item for item in payload["datasets"] if item["name"] == "reference_status")
    target["columns"] = [item for item in target["columns"] if item["name"] != "datetime"]
    target.pop("key", None)  # an explicit key naming datetime would be caught first
    with pytest.raises(ValueError, match="missing index column"):
        DatasetCatalog.from_mapping(payload)


@pytest.mark.spec("SPEC-0008")
def test_row_key_defaults_to_the_index_and_is_required_for_intervals() -> None:
    """Materialization upserts and store reads de-duplicate on the row key, so it
    must be known for every dataset: the catalog index for snapshot frames, an
    explicit declaration for interval frames (whose identity includes the bounds)."""
    catalog = load_catalog()
    assert catalog.dataset("daily_bar").key_columns == ("datetime", "instrument")
    assert catalog.dataset("industry_membership").key_columns == (
        "taxonomy",
        "instrument",
        "valid_from",
    )
    assert catalog.dataset("index_membership").key_columns == (
        "index_code",
        "instrument",
        "valid_from",
    )

    payload = _payload()
    target = next(item for item in payload["datasets"] if item["name"] == "industry_membership")
    target.pop("key")
    with pytest.raises(ValueError, match="must declare its 'key'"):
        DatasetCatalog.from_mapping(payload)

    payload = _payload()
    target = next(item for item in payload["datasets"] if item["name"] == "daily_bar")
    target["key"] = ["datetime", "nope"]
    with pytest.raises(ValueError, match="not declared"):
        DatasetCatalog.from_mapping(payload)


@pytest.mark.spec("SPEC-0008")
def test_duplicate_names_and_priorities_are_rejected() -> None:
    payload = _payload()
    duplicated = copy.deepcopy(payload)
    duplicated["datasets"].append(copy.deepcopy(duplicated["datasets"][0]))
    with pytest.raises(ValueError, match="duplicate dataset name"):
        DatasetCatalog.from_mapping(duplicated)

    clashing = copy.deepcopy(payload)
    target = next(item for item in clashing["datasets"] if item["name"] == "reference_status")
    for source in target["sources"]:
        source["priority"] = 1
    with pytest.raises(ValueError, match="priorities must be unique"):
        DatasetCatalog.from_mapping(clashing)


@pytest.mark.spec("SPEC-0008")
def test_enums_are_closed() -> None:
    payload = _payload()
    target = payload["datasets"][0]
    target["columns"][0]["dtype"] = "float32"
    with pytest.raises(ValueError, match="is not one of"):
        DatasetCatalog.from_mapping(payload)


@pytest.mark.spec("SPEC-0008")
def test_spec_id_matches_the_artifact_stamp_convention(catalog: DatasetCatalog) -> None:
    """Datasets stamp the same ``<name>/v<major>`` form artifacts already use."""
    for dataset in catalog.datasets:
        assert dataset.spec_id == f"{dataset.name}/v{dataset.version}"
    assert get_dataset_spec("reference_status").spec_id == "reference_status/v1"


@pytest.mark.spec("SPEC-0008")
def test_unknown_dataset_lookup_names_what_is_available() -> None:
    with pytest.raises(KeyError, match="industry_membership"):
        get_dataset_spec("industry")
    assert "industry_membership" in list_datasets()


@pytest.mark.spec("SPEC-0008")
def test_instrument_code_map_is_interval_and_valid_from_nullable() -> None:
    """Code-map intervals match warehouse DDL: valid_from is Nullable(Date).

    Consumers must not as-of by trade date for the qlib CN mirror (history is
    split across old/new codes with non-unique cut dates).
    """
    spec = get_dataset_spec("instrument_code_map")
    assert spec.temporal_semantics == "interval"
    assert spec.point_in_time is True
    assert spec.interval is not None
    assert spec.interval.start_column == "valid_from"
    assert spec.interval.end_column == "valid_to"
    assert spec.column("valid_from").nullable is True
    assert spec.column("valid_to").nullable is True
    assert "splits" in spec.description.lower() or "split" in spec.description.lower()
    assert "not unique" in spec.description.lower() or "not fixed" in spec.description.lower()


@pytest.mark.spec("SPEC-0008")
def test_instrument_master_is_the_listing_window_interval() -> None:
    """The security master is the independent "which codes are shares" source (v1.5.0):
    interval `[list_date, delist_date)`, exclusive end (delist_date is the first day
    without trading), list_date never null, one row per instrument."""
    spec = get_dataset_spec("instrument_master")
    assert spec.temporal_semantics == "interval"
    assert spec.point_in_time is True
    assert spec.interval is not None
    assert spec.interval.start_column == "list_date"
    assert spec.interval.end_column == "delist_date"
    assert spec.interval.end_inclusive is False
    assert spec.column("list_date").nullable is False
    assert spec.column("delist_date").nullable is True
    assert spec.column("security_type").dtype == "category"
    assert spec.key_columns == ("instrument", "list_date")
    assert "Depositary Receipt" in spec.description
    assert "reference_status" in spec.description


@pytest.mark.spec("SPEC-0008")
@pytest.mark.parametrize(
    ("language", "file_name"),
    [("en", "dataset_catalog.md"), ("zh-CN", "dataset_catalog.zh-CN.md")],
)
def test_generated_catalog_doc_is_up_to_date(language: str, file_name: str) -> None:
    """Each checked-in doc must equal the renderer output (regenerate via
    scripts/build_dataset_catalog_doc.py), so the readable copies cannot drift
    from the YAML that is the single source of truth."""
    rendered = render_dataset_catalog_markdown(language=language)
    assert (GENERATED_DIR / file_name).read_text(encoding="utf-8") == rendered
    assert "Asia/Shanghai" in rendered
    assert "industry_membership/v1" in rendered


def test_dataset_spec_column_lookup_is_explicit() -> None:
    spec: DatasetSpec = get_dataset_spec("reference_status")
    assert spec.column("paused").dtype == "bool"
    with pytest.raises(KeyError, match="has no column"):
        spec.column("industry_code")
