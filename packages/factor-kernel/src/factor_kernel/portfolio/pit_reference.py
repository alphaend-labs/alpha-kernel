"""Pinned, field-level point-in-time evidence, independent of daily status attrs.

The caller approves each source identity after auditing its producer. Hash and
clock checks establish temporal consistency within that trust boundary; they do
not authenticate a supplier or prove historical reception by a trading system.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = (
    "paused",
    "is_st",
    "limit_exempt",
    "high_limit",
    "low_limit",
    "decision_price",
    "price_factor",
)
BOOL_FIELDS = frozenset({"paused", "is_st", "limit_exempt"})
ALLOWED_KINDS = {
    "paused": {"exchange_notice", "versioned_reference"},
    "is_st": {"exchange_notice", "versioned_reference"},
    "limit_exempt": {"exchange_notice", "regulatory_rule", "versioned_reference"},
    "high_limit": {"exchange_notice", "regulatory_rule", "versioned_reference"},
    "low_limit": {"exchange_notice", "regulatory_rule", "versioned_reference"},
    "decision_price": {"market_event"},
    "price_factor": {"versioned_reference", "corporate_action"},
}
COLUMNS = (
    "datetime",
    "instrument",
    "field",
    "value",
    "effective_at",
    "expires_at",
    "available_at",
    "version",
    "evidence_id",
)


def session_clock(day: object, time: str) -> pd.Timestamp:
    """All session labels are Shanghai calendar dates; clocks are offset aware."""
    date = pd.Timestamp(day)
    if pd.isna(date) or date.tzinfo is not None or date != date.normalize():
        raise ValueError("session labels must be non-null naive calendar dates")
    return pd.Timestamp(f"{date.date()} {time}", tz="Asia/Shanghai")


def aware_times(values: pd.Series, name: str) -> pd.Series:
    def is_aware(value: object) -> bool:
        try:
            parsed = pd.Timestamp(value)
            return not pd.isna(parsed) and parsed.tzinfo is not None
        except (TypeError, ValueError):
            return False

    if len(values) and not values.map(is_aware).all():
        raise ValueError(f"{name} requires non-null timestamps with explicit UTC offsets")
    return pd.to_datetime(values, utc=True, errors="raise", format="mixed")


def daily_keys(frame: pd.DataFrame) -> pd.DataFrame:
    if not {"datetime", "instrument"}.issubset(frame):
        raise ValueError("execution keys require datetime and instrument")
    keys = frame[["datetime", "instrument"]].copy()
    keys["datetime"] = pd.to_datetime(keys.datetime, errors="raise")
    if (
        keys.isna().any().any()
        or not keys.instrument.map(lambda x: isinstance(x, str) and bool(x.strip())).all()
    ):
        raise ValueError("execution keys must be non-null dates and nonempty instrument strings")
    keys["instrument"] = keys.instrument.str.strip()
    for day in keys.datetime.unique():
        session_clock(day, "09:30:00")
    if keys.empty or keys.duplicated().any():
        raise ValueError("execution keys must be nonempty and unique")
    return keys.sort_values(["datetime", "instrument"], ignore_index=True)


@dataclass(frozen=True)
class EvidenceSource:
    """An operator-approved immutable source, not an untrusted attrs assertion.

    CSV/Parquet bytes contain the facts themselves. A separate digest without
    binding the consumed values to those bytes would not be sufficient.
    """

    path: str
    sha256: str
    kind: str


class PointInTimeValidationError(ValueError):
    def __init__(self, issues: pd.DataFrame):
        self.issues = issues.copy()
        sample = issues.head(5).to_dict("records")
        super().__init__(
            f"point-in-time evidence rejected {len(issues)} field/key checks: {sample}"
        )


class PointInTimeReference:
    """Read-only snapshot of approved evidence bytes and the original key set.

    No public constructor accepts prepared frames or verified booleans. Source
    files are read once; later filesystem changes cannot mutate this snapshot.
    """

    def __init__(self, keys: pd.DataFrame, sources: tuple[EvidenceSource, ...]):
        self._keys = daily_keys(keys)
        self._source_manifest: list[dict[str, str]] = []
        frames: list[pd.DataFrame] = []
        if not sources:
            # Permit a complete missing-evidence audit; require() still blocks
            # execution before any orders. Empty evidence never means verified.
            self._groups = {}
            self._key_set = set(self._keys.itertuples(index=False, name=None))
            self._facts_digest = hashlib.sha256(b"").hexdigest()
            return
        for source in sources:
            path = Path(source.path)
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != source.sha256 or len(source.sha256) != 64:
                raise ValueError(f"evidence SHA-256 mismatch: {path.name}")
            if path.suffix == ".csv":
                frame = pd.read_csv(
                    io.BytesIO(payload),
                    dtype={"instrument": str, "version": str, "evidence_id": str},
                )
            elif path.suffix == ".parquet":
                frame = pd.read_parquet(io.BytesIO(payload))
            else:
                raise ValueError("evidence sources must be CSV or Parquet")
            if missing := set(COLUMNS) - set(frame):
                raise ValueError(f"evidence source missing columns: {sorted(missing)}")
            frame = frame[list(COLUMNS)].copy()
            if (
                frame.empty
                or frame[["datetime", "instrument", "field", "version", "evidence_id"]]
                .isna()
                .any()
                .any()
            ):
                raise ValueError(
                    "evidence facts must have nonempty keys, versions and evidence IDs"
                )
            for name in ["instrument", "field", "version", "evidence_id"]:
                if not frame[name].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
                    raise ValueError(f"evidence {name} must contain nonempty strings")
            if not frame.field.isin(FIELDS).all():
                raise ValueError(
                    "unsupported evidence field: daily has_bar and posterior fields are not PIT anchors"
                )
            if not frame.field.map(lambda f, kind=source.kind: kind in ALLOWED_KINDS[f]).all():
                raise ValueError(
                    "evidence source kind cannot establish these fields at the decision time"
                )
            frame["datetime"] = pd.to_datetime(frame.datetime, errors="raise")
            for day in frame.datetime.unique():
                session_clock(day, "09:30:00")
            for name in ["effective_at", "expires_at", "available_at"]:
                frame[name] = aware_times(frame[name], name)
            if (frame.expires_at <= frame.effective_at).any():
                raise ValueError("evidence validity intervals must be positive half-open intervals")
            frame["source_sha256"] = digest
            frame["source_kind"] = source.kind
            frames.append(frame)
            self._source_manifest.append({"path": str(path), "sha256": digest, "kind": source.kind})
        facts = pd.concat(frames, ignore_index=True)
        keycols = ["datetime", "instrument", "field", "effective_at", "available_at"]
        if facts.duplicated(keycols).any():
            raise ValueError("ambiguous evidence revisions for a field/key and clock")
        facts = facts.sort_values([*keycols], ignore_index=True)
        self._groups = {
            key: frame.copy()
            for key, frame in facts.groupby(["datetime", "instrument"], sort=False)
        }
        self._key_set = set(self._keys.itertuples(index=False, name=None))
        self._facts_digest = hashlib.sha256(facts.to_csv(index=False).encode()).hexdigest()

    @property
    def keys(self) -> pd.DataFrame:
        return self._keys.copy()

    @property
    def manifest(self) -> dict[str, object]:
        return {
            "spec": "point_in_time_reference/v1",
            "sources": [dict(x) for x in self._source_manifest],
            "facts_sha256": self._facts_digest,
            "execution_key_count": len(self._keys),
            "execution_keys_sha256": hashlib.sha256(
                self._keys.to_csv(index=False).encode()
            ).hexdigest(),
            "validation": "pinned_values_and_bitemporal_clocks",
            "trust_boundary": "caller-audited source producers; hashes do not authenticate suppliers",
            "system_reception_verified": False,
        }

    def at(
        self,
        day: object,
        instrument: str,
        clock: pd.Timestamp,
        *,
        require_decision_price: bool = True,
    ) -> dict[str, object]:
        """Read current matching state; sizing prices are required only at observation."""
        day = pd.Timestamp(day)
        if (
            clock.tzinfo is None
            or clock.tz_convert("Asia/Shanghai").normalize().date() != day.date()
        ):
            raise ValueError("consumption clock must have an explicit offset and match the session")
        if (day, instrument) not in self._key_set:
            raise ValueError(f"missing execution key {instrument}@{day.date()}")
        facts = self._groups.get((day, instrument))
        result: dict[str, object] = {}
        evidence: dict[str, str] = {}
        if facts is not None:
            eligible = facts[(facts.effective_at <= clock) & (facts.available_at <= clock)]
            for field, versions in eligible.groupby("field", sort=False):
                # The most recently published eligible revision of the latest
                # effective event wins, independent of input row ordering.
                row = versions.sort_values(["effective_at", "available_at"]).iloc[-1]
                # An expired latest revision must not resurrect an older value.
                if row.expires_at <= clock:
                    continue
                value = row.value
                if field in BOOL_FIELDS:
                    if isinstance(value, str):
                        value = {"true": True, "false": False, "1": True, "0": False}.get(
                            value.lower()
                        )
                    elif not pd.isna(value) and value in (0, 1):
                        value = bool(value)
                    else:
                        value = None
                    if not isinstance(value, (bool, np.bool_)):
                        continue
                    result[field] = bool(value)
                else:
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(number) or number <= 0:
                        continue
                    result[field] = number
                evidence[field] = str(row.evidence_id)
        missing = [f for f in BOOL_FIELDS if f not in result]
        # A proven suspension needs no price and must not become a price gap.
        if not missing and not result["paused"]:
            required_prices = (
                ("price_factor", "decision_price") if require_decision_price else ("price_factor",)
            )
            missing += [f for f in required_prices if f not in result]
            if not result["limit_exempt"]:
                missing += [f for f in ("high_limit", "low_limit") if f not in result]
                if not missing and result["high_limit"] < result["low_limit"]:
                    missing.append("high_limit>=low_limit")
        if missing:
            raise PointInTimeValidationError(
                pd.DataFrame(
                    [
                        {
                            "datetime": day,
                            "instrument": instrument,
                            "field": f,
                            "consumed_at": clock.isoformat(),
                            "reason": "no_valid_approved_fact_before_cutoff",
                        }
                        for f in sorted(set(missing))
                    ]
                )
            )
        result["evidence_ids"] = evidence
        return result

    def audit(self, cutoff: str = "09:30:00") -> pd.DataFrame:
        issues = []
        # Most unavailable historical windows have no approved facts at all.
        # Vectorize those failures without millions of tiny DataFrames.
        known = (
            self._keys.apply(lambda row: (row.datetime, row.instrument) in self._groups, axis=1)
            if self._groups
            else pd.Series(False, index=self._keys.index)
        )
        missing_keys = self._keys.loc[~known]
        if not missing_keys.empty:
            missing = missing_keys.merge(pd.DataFrame({"field": sorted(BOOL_FIELDS)}), how="cross")
            clocks = {
                day: session_clock(day, cutoff).isoformat()
                for day in missing_keys.datetime.unique()
            }
            missing["consumed_at"] = missing.datetime.map(clocks)
            missing["reason"] = "no_approved_status_evidence; prices_not_yet_evaluated"
            issues.append(missing)
        for day, instrument in self._keys.loc[known].itertuples(index=False, name=None):
            try:
                self.at(day, instrument, session_clock(day, cutoff))
            except PointInTimeValidationError as exc:
                issues.append(exc.issues)
        return (
            pd.concat(issues, ignore_index=True)
            if issues
            else pd.DataFrame(columns=["datetime", "instrument", "field", "consumed_at", "reason"])
        )

    def require(self, cutoff: str = "09:30:00") -> None:
        issues = self.audit(cutoff)
        if not issues.empty:
            raise PointInTimeValidationError(issues)
