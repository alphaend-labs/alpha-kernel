"""Rename the ``calculation_engine`` recorded in alpha150 factor caches (internal #449).

The engine identifier moved from the old repository-named value to
``alphaloop_market_index_adapter``. The computation did not change, so the cached
factor values stay valid; only ``cache_manifest.json`` and ``cache_status.json``
need the new name, otherwise the runner's cache contract check refuses them.

The migration is strict: a file is rewritten only when it is exactly an old-engine
v3 cache record (same ``schema_version``, the old engine, the contract fields the
runner writes and nothing unexpected). Every file is checked before any is written,
so an unexpected record stops the run with nothing changed. Files already carrying
the new engine are left alone. Pass cache directories explicitly; historical
experiment directories are meant to stay as they were and are never searched for.

What it does not promise: the files are replaced one by one, so this is not a
transaction across files. Stop anything that writes to these caches before running
it. Each file is re-read just before it is replaced and must still have the bytes
that were checked, otherwise the run stops there. If it stops partway, the files
already replaced are migrated and the rest are not; the script is idempotent, so
rerun it to finish.

    python scripts/migrate_alpha150_cache_engine.py <cache_dir> [<cache_dir> ...]          # dry run
    python scripts/migrate_alpha150_cache_engine.py <cache_dir> [<cache_dir> ...] --apply
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = "alphaloop_market_index_v3"
OLD_ENGINE = "stockbenchmark_alphaloop_adapter"
NEW_ENGINE = "alphaloop_market_index_adapter"

MANIFEST_NAME = "cache_manifest.json"
STATUS_NAME = "cache_status.json"
CONTRACT_KEYS = frozenset(
    {"schema_version", "calculation_engine", "provider_uri", "market", "start_time", "end_time"}
)
# cache_status.json is the contract plus progress counters.
STATUS_EXTRA_KEYS = frozenset({"factor_count", "completed", "failed", "updated_at"})
# Derived sign-aligned caches record where their signs came from.
MANIFEST_EXTRA_KEYS = frozenset({"factor_count", "sign_alignment"})


@dataclass(frozen=True)
class Plan:
    path: Path
    action: str  # "migrate" | "already_migrated" | "refuse"
    reason: str = ""
    sha256: str = ""  # of the bytes that were checked


class ChangedSinceCheck(RuntimeError):
    """A file no longer has the bytes the plan checked."""


def plan_file(path: Path) -> Plan:
    try:
        data = path.read_bytes()
        record = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as exc:
        return Plan(path, "refuse", f"unreadable JSON: {exc}")
    if not isinstance(record, dict):
        return Plan(path, "refuse", "not a JSON object")
    extras = STATUS_EXTRA_KEYS if path.name == STATUS_NAME else MANIFEST_EXTRA_KEYS
    allowed = CONTRACT_KEYS | extras
    missing = sorted(CONTRACT_KEYS - record.keys())
    extra = sorted(record.keys() - allowed)
    if missing or extra:
        return Plan(path, "refuse", f"unexpected keys: missing={missing} extra={extra}")
    if record["schema_version"] != SCHEMA_VERSION:
        return Plan(path, "refuse", f"schema_version is {record['schema_version']!r}")
    engine = record["calculation_engine"]
    if engine == NEW_ENGINE:
        return Plan(path, "already_migrated")
    if engine != OLD_ENGINE:
        return Plan(path, "refuse", f"calculation_engine is {engine!r}")
    return Plan(path, "migrate", sha256=hashlib.sha256(data).hexdigest())


def plan_directory(directory: Path) -> list[Plan]:
    if not directory.is_dir():
        return [Plan(directory, "refuse", "not a directory")]
    files = [directory / name for name in (MANIFEST_NAME, STATUS_NAME)]
    present = [path for path in files if path.is_file()]
    if not present:
        return [Plan(directory, "refuse", f"neither {MANIFEST_NAME} nor {STATUS_NAME} present")]
    return [plan_file(path) for path in present]


def rewrite(plan: Plan) -> None:
    """Replace only the engine value, keeping key order and the file's trailing newline."""
    path = plan.path
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != plan.sha256:
        raise ChangedSinceCheck(f"{path} changed after it was checked; not written")
    text = data.decode("utf-8")
    record = json.loads(text)
    record["calculation_engine"] = NEW_ENGINE
    body = json.dumps(record, indent=2, ensure_ascii=False)
    if text.endswith("\n"):
        body += "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(body)
        os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache_dirs", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true", help="write the changes (default: dry run)")
    args = parser.parse_args(argv)

    plans = [plan for directory in args.cache_dirs for plan in plan_directory(directory)]
    for plan in plans:
        suffix = f" ({plan.reason})" if plan.reason else ""
        print(f"{plan.action:16s} {plan.path}{suffix}")
    refused = [plan for plan in plans if plan.action == "refuse"]
    if refused:
        print(f"refused {len(refused)} file(s); nothing written", file=sys.stderr)
        return 1
    to_migrate = [plan for plan in plans if plan.action == "migrate"]
    if not args.apply:
        print(f"dry run: {len(to_migrate)} file(s) would be migrated; pass --apply to write")
        return 0
    done = 0
    for plan in to_migrate:
        try:
            rewrite(plan)
        except (OSError, ChangedSinceCheck) as exc:
            print(
                f"stopped after migrating {done} of {len(to_migrate)} file(s): {exc}; "
                "rerun to finish (already migrated files are skipped)",
                file=sys.stderr,
            )
            return 1
        done += 1
    print(f"migrated {done} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
