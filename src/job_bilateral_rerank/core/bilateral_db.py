"""SQLite WAL storage, atomic JSON snapshots, and policy loader."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterator


class BilateralDomainError(Exception):
    """Base exception for bilateral reranking domain failures."""


class PolicyConfigError(BilateralDomainError):
    """Raised when policy configuration cannot be loaded or validated."""


class QuotaConservationError(BilateralDomainError):
    """Raised when cold-start exposure quota conservation invariants fail."""


SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS exposure_impressions (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        candidate_id TEXT NOT NULL,
        job_id TEXT NOT NULL,
        employer_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        event_ts REAL NOT NULL,
        slate_id TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_exposure_cand_job_ts
    ON exposure_impressions (candidate_id, job_id, event_ts)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_exposure_cand_emp_ts
    ON exposure_impressions (candidate_id, employer_id, event_ts)
    """,
    """
    CREATE TABLE IF NOT EXISTS employer_coldstart_quotas (
        job_id TEXT PRIMARY KEY,
        employer_id TEXT NOT NULL,
        target_slots INTEGER NOT NULL,
        delivered_slots INTEGER NOT NULL DEFAULT 0,
        priority_weight TEXT NOT NULL DEFAULT '1.0',
        deadline_ts REAL NOT NULL,
        active INTEGER NOT NULL DEFAULT 1,
        updated_ts REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS quota_allocation_runs (
        run_id TEXT PRIMARY KEY,
        total_budget INTEGER NOT NULL,
        allocated_sum INTEGER NOT NULL,
        created_ts REAL NOT NULL,
        allocations_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS slate_issuances (
        slate_id TEXT PRIMARY KEY,
        candidate_id TEXT NOT NULL,
        issued_ts REAL NOT NULL,
        requested_k INTEGER NOT NULL,
        returned_k INTEGER NOT NULL,
        eligible_count INTEGER NOT NULL,
        coldstart_slots_used INTEGER NOT NULL,
        ood_flagged_count INTEGER NOT NULL,
        metrics_json TEXT NOT NULL,
        taxonomy_version TEXT NOT NULL DEFAULT 'legacy',
        taxonomy_fingerprint TEXT NOT NULL DEFAULT '',
        input_fingerprint TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS slate_slot_audits (
        audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
        slate_id TEXT NOT NULL,
        rank_position INTEGER NOT NULL,
        job_id TEXT NOT NULL,
        employer_id TEXT NOT NULL,
        bilateral_prob REAL NOT NULL,
        fatigue_multiplier REAL NOT NULL,
        quota_boosted INTEGER NOT NULL,
        rrf_score REAL NOT NULL,
        taxonomy_version TEXT NOT NULL DEFAULT 'legacy',
        FOREIGN KEY (slate_id) REFERENCES slate_issuances(slate_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_slate_audits_slate
    ON slate_slot_audits (slate_id, rank_position)
    """,
    """
    CREATE TABLE IF NOT EXISTS taxonomy_version_registry (
        version_id TEXT PRIMARY KEY,
        effective_ts REAL NOT NULL,
        content_fingerprint TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        registered_ts REAL NOT NULL
    )
    """,
)

# Additive, idempotent column migrations for databases created before caliber
# versioning existed.  New tables already declare these columns.
_LEGACY_COLUMN_MIGRATIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "slate_issuances": (
        ("taxonomy_version", "TEXT NOT NULL DEFAULT 'legacy'"),
        ("taxonomy_fingerprint", "TEXT NOT NULL DEFAULT ''"),
        ("input_fingerprint", "TEXT NOT NULL DEFAULT ''"),
    ),
    "slate_slot_audits": (
        ("taxonomy_version", "TEXT NOT NULL DEFAULT 'legacy'"),
    ),
}


class BilateralDatabase:
    """Thread-safe SQLite WAL repository wrapper for state propagation across modules."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            for stmt in SCHEMA_STATEMENTS:
                conn.execute(stmt)
            self._run_additive_migrations(conn)

    @staticmethod
    def _run_additive_migrations(conn: sqlite3.Connection) -> None:
        """Backfill versioning columns on pre-existing databases (idempotent)."""
        for table, columns in _LEGACY_COLUMN_MIGRATIONS.items():
            existing = {
                str(row["name"])
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for column_name, column_ddl in columns:
                if column_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column_name} {column_ddl}")

    def journal_mode(self) -> str:
        with self.transaction() as conn:
            row = conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    def table_counts(self) -> dict[str, int]:
        tables = (
            "exposure_impressions",
            "employer_coldstart_quotas",
            "quota_allocation_runs",
            "slate_issuances",
            "slate_slot_audits",
            "taxonomy_version_registry",
        )
        counts: dict[str, int] = {}
        with self.transaction() as conn:
            for table in tables:
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
                counts[table] = int(row["cnt"]) if row else 0
        return counts


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Atomically persist JSON payload via temp file and os.replace."""
    destination = Path(target_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(destination.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, destination)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return destination


def load_policy_config(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate JSON policy configuration from path or project default."""
    if policy_path is None:
        env_path = os.environ.get("BILATERAL_POLICY_PATH")
        if env_path:
            resolved = Path(env_path)
        else:
            resolved = Path(__file__).resolve().parents[3] / "configs" / "bilateral_policy.json"
    else:
        resolved = Path(policy_path)
    if not resolved.is_file():
        raise PolicyConfigError(f"Policy config file not found: {resolved}")
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyConfigError(f"Failed to parse policy JSON {resolved}: {exc}") from exc
    required_sections = ("calibration", "eligibility", "fatigue", "quota", "rerank")
    missing = [key for key in required_sections if key not in data]
    if "taxonomy" not in data and "taxonomy_versions" not in data:
        missing.append("taxonomy|taxonomy_versions")
    if missing:
        raise PolicyConfigError(f"Policy config missing required sections: {', '.join(missing)}")
    return data
