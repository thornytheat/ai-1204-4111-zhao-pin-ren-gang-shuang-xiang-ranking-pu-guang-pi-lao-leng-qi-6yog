"""Public service facade for M7 slate issuance ledger and cross-module reconciliation."""

from __future__ import annotations

import json
import time
from typing import Any, Iterable

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase, load_policy_config
from job_bilateral_rerank.employer_quota_booster.service import EmployerQuotaBoosterService
from job_bilateral_rerank.exposure_fatigue_decay.contracts import ExposureEventRecord
from job_bilateral_rerank.exposure_fatigue_decay.service import ExposureFatigueDecayService
from job_bilateral_rerank.fairness_slot_rerank.service import FairnessSlotRerankService
from job_bilateral_rerank.match_outcome_ledger.contracts import (
    ReconciliationAuditReport,
    RerankWorkflowRequest,
    SlateIssuanceOutcome,
)
from job_bilateral_rerank.match_outcome_ledger.reconciliation_orchestrator import (
    ReconciliationOrchestrator,
)
from job_bilateral_rerank.mutual_interest_scorer.service import MutualInterestScorerService
from job_bilateral_rerank.salary_city_guard.service import SalaryCityGuardService
from job_bilateral_rerank.skill_graph_aligner.contracts import HistoricalApplicationRecord
from job_bilateral_rerank.skill_graph_aligner.service import SkillGraphAlignerService


class MatchOutcomeLedgerService:
    """Coordinates end-to-end bilateral reranking, exposure state updates, and reconciliation."""

    def __init__(
        self,
        db: BilateralDatabase,
        policy_config: dict[str, Any],
    ) -> None:
        self.db = db
        self.policy_config = policy_config
        self.skill_service = SkillGraphAlignerService.from_config(policy_config)
        self.bilateral_service = MutualInterestScorerService.from_config(policy_config)
        self.guard_service = SalaryCityGuardService.from_config(policy_config)
        self.fatigue_service = ExposureFatigueDecayService.from_config(db, policy_config)
        self.quota_service = EmployerQuotaBoosterService.from_config(db, policy_config)
        self.rerank_service = FairnessSlotRerankService.from_config(policy_config)
        self._orchestrator = ReconciliationOrchestrator(
            db=db,
            skill_service=self.skill_service,
            bilateral_service=self.bilateral_service,
            guard_service=self.guard_service,
            fatigue_service=self.fatigue_service,
            quota_service=self.quota_service,
            rerank_service=self.rerank_service,
        )
        self._register_taxonomy_versions()

    @classmethod
    def from_paths(
        cls,
        db_path: str,
        policy_path: str | None = None,
    ) -> "MatchOutcomeLedgerService":
        db = BilateralDatabase(db_path)
        config = load_policy_config(policy_path)
        return cls(db=db, policy_config=config)

    def _register_taxonomy_versions(self) -> None:
        """Freeze every configured taxonomy version into the WAL registry (immutable upsert)."""
        now_ts = time.time()
        with self.db.transaction() as conn:
            for version in self.skill_service.registry.versions:
                fingerprint = self.skill_service.caliber_fingerprint(version.version_id)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO taxonomy_version_registry
                        (version_id, effective_ts, content_fingerprint, description, registered_ts)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        version.version_id,
                        float(version.effective_ts),
                        fingerprint,
                        version.description,
                        now_ts,
                    ),
                )
                # A version_id is immutable: if content changed under the same id, refuse.
                row = conn.execute(
                    "SELECT content_fingerprint FROM taxonomy_version_registry WHERE version_id = ?",
                    (version.version_id,),
                ).fetchone()
                if row is not None and str(row["content_fingerprint"]) != fingerprint:
                    raise RuntimeError(
                        f"Taxonomy version '{version.version_id}' content fingerprint conflicts "
                        "with the frozen registry entry; version content is immutable"
                    )

    def recommend_and_commit(
        self,
        request: RerankWorkflowRequest,
        application_history: Iterable[HistoricalApplicationRecord] = (),
    ) -> SlateIssuanceOutcome:
        """Run full 6-module reranking pipeline and optionally persist WAL state transitions."""
        return self._orchestrator.execute_and_record(
            request=request,
            application_history=application_history,
        )

    def record_feedback_event(self, event: ExposureEventRecord) -> int:
        """Record candidate click, apply, or skip feedback into M4 fatigue tracker."""
        return self.fatigue_service.record_event(event)

    def reconcile_ledger(self) -> ReconciliationAuditReport:
        """Run conservation and integrity reconciliation across M4, M5, and M7."""
        return self._orchestrator.reconcile()

    def list_slate_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """Retrieve recent committed slate issuance records from SQLite WAL."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT slate_id, candidate_id, issued_ts, requested_k, returned_k,
                       eligible_count, coldstart_slots_used, ood_flagged_count, metrics_json,
                       taxonomy_version, taxonomy_fingerprint, input_fingerprint
                FROM slate_issuances
                ORDER BY issued_ts DESC, slate_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            result.append(
                {
                    "slate_id": str(row["slate_id"]),
                    "candidate_id": str(row["candidate_id"]),
                    "issued_ts": float(row["issued_ts"]),
                    "requested_k": int(row["requested_k"]),
                    "returned_k": int(row["returned_k"]),
                    "eligible_count": int(row["eligible_count"]),
                    "coldstart_slots_used": int(row["coldstart_slots_used"]),
                    "ood_flagged_count": int(row["ood_flagged_count"]),
                    "metrics": json.loads(str(row["metrics_json"])),
                    "taxonomy_version": str(row["taxonomy_version"]),
                    "taxonomy_fingerprint": str(row["taxonomy_fingerprint"]),
                    "input_fingerprint": str(row["input_fingerprint"]),
                }
            )
        return result

    def list_taxonomy_versions(self) -> list[dict[str, Any]]:
        """Return the frozen taxonomy caliber registry rows for audit."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT version_id, effective_ts, content_fingerprint, description, registered_ts
                FROM taxonomy_version_registry
                ORDER BY effective_ts ASC, version_id ASC
                """
            ).fetchall()
        return [
            {
                "version_id": str(row["version_id"]),
                "effective_ts": float(row["effective_ts"]),
                "content_fingerprint": str(row["content_fingerprint"]),
                "description": str(row["description"]),
                "registered_ts": float(row["registered_ts"]),
            }
            for row in rows
        ]

    def caliber_audit_report(self) -> dict[str, Any]:
        """Cross-slate caliber reconciliation: verify every slate/slot stays on its pinned version."""
        with self.db.transaction() as conn:
            slate_rows = conn.execute(
                """
                SELECT taxonomy_version,
                       COUNT(*) AS slate_count,
                       COALESCE(SUM(returned_k), 0) AS slot_count
                FROM slate_issuances
                GROUP BY taxonomy_version
                ORDER BY taxonomy_version
                """
            ).fetchall()
            slot_rows = conn.execute(
                """
                SELECT taxonomy_version, COUNT(*) AS slot_count
                FROM slate_slot_audits
                GROUP BY taxonomy_version
                ORDER BY taxonomy_version
                """
            ).fetchall()
            drift_rows = conn.execute(
                """
                SELECT s.slate_id, s.taxonomy_version AS slate_version,
                       a.rank_position, a.job_id, a.taxonomy_version AS slot_version
                FROM slate_issuances s
                JOIN slate_slot_audits a ON a.slate_id = s.slate_id
                WHERE s.taxonomy_version != a.taxonomy_version
                ORDER BY s.slate_id, a.rank_position
                """
            ).fetchall()
            fingerprint_rows = conn.execute(
                """
                SELECT DISTINCT taxonomy_version, taxonomy_fingerprint
                FROM slate_issuances
                ORDER BY taxonomy_version
                """
            ).fetchall()
            job_caliber_rows = conn.execute(
                """
                SELECT a.job_id,
                       GROUP_CONCAT(DISTINCT a.taxonomy_version) AS calibers,
                       COUNT(DISTINCT a.taxonomy_version) AS caliber_count
                FROM slate_slot_audits a
                GROUP BY a.job_id
                HAVING caliber_count > 1
                ORDER BY a.job_id
                """
            ).fetchall()

        frozen = {item["version_id"]: item["content_fingerprint"] for item in self.list_taxonomy_versions()}
        fingerprint_drift: list[str] = []
        for row in fingerprint_rows:
            version_id = str(row["taxonomy_version"])
            fingerprint = str(row["taxonomy_fingerprint"])
            if version_id in frozen and frozen[version_id] != fingerprint:
                fingerprint_drift.append(version_id)

        return {
            "consistent": not drift_rows and not fingerprint_drift,
            "slates_by_caliber": [
                {
                    "taxonomy_version": str(row["taxonomy_version"]),
                    "slate_count": int(row["slate_count"]),
                    "slot_count": int(row["slot_count"]),
                }
                for row in slate_rows
            ],
            "slots_by_caliber": [
                {
                    "taxonomy_version": str(row["taxonomy_version"]),
                    "slot_count": int(row["slot_count"]),
                }
                for row in slot_rows
            ],
            "slot_caliber_drift_count": len(drift_rows),
            "fingerprint_drift_versions": fingerprint_drift,
            "jobs_ranked_under_multiple_calibers": [
                {
                    "job_id": str(row["job_id"]),
                    "calibers": str(row["calibers"]).split(","),
                }
                for row in job_caliber_rows
            ],
        }
