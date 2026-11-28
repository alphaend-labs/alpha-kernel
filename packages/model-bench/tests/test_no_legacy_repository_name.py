"""The old repository name does not come back into code, schemas or scripts (internal #449).

Artifact identifiers (formula language, catalog id, schema ``$id``, the alpha150
cache engine) were renamed before the first public release. This guard covers
every member's source and packaged schemas, the checked-in configs and the root
``scripts/``. The historical server data root ``/shared/stockbenchmark`` is a path,
not an identifier, and stays allowed, as does the one migration script that must
name the old value to recognize it.
"""

from __future__ import annotations

import re

from repo_env import REPO_ROOT

LEGACY = re.compile(r"stock[-_ ]?bench", re.IGNORECASE)
ALLOWED_SPELLINGS = ("/shared/stockbenchmark", "shared_stockbenchmark")
ALLOWED_FILES = {"scripts/migrate_alpha150_cache_engine.py"}
SCANNED = (
    "packages/factor-kernel/src",
    "packages/data-connector/src",
    "packages/model-bench/src",
    "packages/model-bench/configs",
    "scripts",
)
SUFFIXES = {".py", ".json", ".yaml", ".yml", ".sh", ".toml", ".txt"}


def legacy_mentions(text: str) -> list[str]:
    hits = []
    for line in text.splitlines():
        stripped = line
        for allowed in ALLOWED_SPELLINGS:
            stripped = stripped.replace(allowed, "")
        if LEGACY.search(stripped):
            hits.append(line.strip())
    return hits


def test_no_legacy_name_in_code_schemas_configs_or_scripts() -> None:
    found: dict[str, list[str]] = {}
    for top in SCANNED:
        for path in sorted((REPO_ROOT / top).rglob("*")):
            relative = path.relative_to(REPO_ROOT).as_posix()
            if not path.is_file() or path.suffix not in SUFFIXES or relative in ALLOWED_FILES:
                continue
            if "/vendor/" in relative or "__pycache__" in relative:
                continue
            hits = legacy_mentions(path.read_text(encoding="utf-8", errors="replace"))
            if hits:
                found[relative] = hits
    assert not found, found


def test_guard_catches_each_spelling() -> None:
    for text in (
        '"calculation_engine": "stockbenchmark_alphaloop_adapter"',
        "https://stockbenchmark.local/schemas/x.json",
        "StockBenchmark Factor Definition",
        "import stock_benchmark",
        "uv run stock-benchmark",
    ):
        assert legacy_mentions(text), text
    assert not legacy_mentions('provider_uri: "/shared/stockbenchmark/qlib_data"')
    assert not legacy_mentions("- ../defaults/paths/shared_stockbenchmark.yaml")
