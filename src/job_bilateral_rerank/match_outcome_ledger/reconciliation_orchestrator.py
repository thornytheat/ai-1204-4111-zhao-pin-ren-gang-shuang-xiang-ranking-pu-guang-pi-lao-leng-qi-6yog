"""Cross-module bilateral reranking orchestrator and SQLite WAL reconciliation engine."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase, BilateralDomainError
from job_bilateral_rerank.employer_quota_booster.service import EmployerQuotaBoosterService
from job_bilateral_rerank.exposure_fatigue_decay.contracts import ExposureEventRecord
from job_bilateral_rerank.exposure_fatigue_decay.service import ExposureFatigueDecayService
from job_bilateral_rerank.fairness_slot_rerank.contracts import RerankSlateResult
from job_bilateral_rerank.fairness_slot_rerank.service import FairnessSlotRerankService
from job_bilateral_rerank.match_outcome_ledger.contracts import (
    ReconciliationAuditReport,
    RerankWorkflowRequest,
    SlateIssuanceOutcome,
)
from job_bilateral_rerank.mutual_interest_scorer.contracts import BilateralFeatureInput
from job_bilateral_rerank.mutual_interest_scorer.service import MutualInterestScorerService
from job_bilateral_rerank.salary_city_guard.contracts import (
    CandidateEligibilityProfile,
    JobEligibilityListing,
)
from job_bilateral_rerank.salary_city_guard.service import SalaryCityGuardService
from job_bilateral_rerank.skill_graph_aligner.contracts import (
    HistoricalApplicationRecord,
    SkillAlignmentQuery,
)
from job_bilateral_rerank.skill_graph_aligner.service import SkillGraphAlignerService
from job_bilateral_rerank.skill_graph_aligner.versioned_taxonomy import VersionResolution


class SlateCaliberDriftError(BilateralDomainError):
    """Raised when a re-run of an existing slate would change its pinned caliber or inputs."""


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class ReconciliationOrchestrator:
    """Executes M1->M6 reranking pipeline and commits/reconciles WAL state across M4, M5, and M7."""

    def __init__(
        self,
        db: BilateralDatabase,
        skill_service: SkillGraphAlignerService,
        bilateral_service: MutualInterestScorerService,
        guard_service: SalaryCityGuardService,
        fatigue_service: ExposureFatigueDecayService,
        quota_service: EmployerQuotaBoosterService,
        rerank_service: FairnessSlotRerankService,
    ) -> None:
        self.db = db
        self.skill_service = skill_service
        self.bilateral_service = bilateral_service
        self.guard_service = guard_service
        self.fatigue_service = fatigue_service
        self.quota_service = quota_service
        self.rerank_service = rerank_service

    def _derive_slate_id(self, candidate_id: str, reference_ts: float, job_ids: list[str]) -> str:
        existing_count = self.db.table_counts().get("slate_issuances", 0)
        seed = f"{candidate_id}|{reference_ts:.3f}|{existing_count}|{','.join(job_ids)}"
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
        return f"slate_{digest}"

    def _resolve_caliber(
        self,
        request: RerankWorkflowRequest,
    ) -> tuple[str, str]:
        """Return (version_id, fingerprint), honoring an explicit pin or temporal resolution."""
        if request.pinned_taxonomy_version is not None:
            version_id = request.pinned_taxonomy_version
            fingerprint = self.skill_service.caliber_fingerprint(version_id)
            return version_id, fingerprint
        resolution: VersionResolution = self.skill_service.resolve_caliber(request.reference_ts)
        return resolution.version_id, resolution.fingerprint

    def _compute_input_fingerprint(
        self,
        request: RerankWorkflowRequest,
        application_history: Iterable[HistoricalApplicationRecord],
        taxonomy_version: str,
    ) -> str:
        """Hash every ranking input so a same-batch re-run cannot silently drift."""
        cand = request.candidate
        candidate_payload = {
            "candidate_id": cand.candidate_id,
            "skills": dict(sorted(cand.skills.items())),
            "salary": [cand.expected_salary_min_k, cand.expected_salary_max_k],
            "experience_years": cand.experience_years,
            "city": cand.city,
            "lat": cand.lat,
            "lon": cand.lon,
            "max_commute_km": cand.max_commute_km,
            "accepts_relocation": cand.accepts_relocation,
            "preferred_cities": list(cand.preferred_cities),
        }
        jobs_payload = [
            {
                "job_id": job.job_id,
                "employer_id": job.employer_id,
                "industry": job.industry,
                "role_family": job.role_family,
                "required_skills": list(job.required_skills),
                "preferred_skills": list(job.preferred_skills),
                "salary": [job.salary_min_k, job.salary_max_k],
                "experience": [job.exp_min_years, job.exp_max_years],
                "city": job.city,
                "lat": job.lat,
                "lon": job.lon,
                "work_mode": job.work_mode,
                "apply_logit": job.apply_logit,
                "reply_logit": job.reply_logit,
                "career_fit": job.career_fit,
                "recruiter_responsiveness": job.recruiter_responsiveness,
                "salary_attractiveness": job.salary_attractiveness,
                "relevance_label": job.relevance_label,
            }
            for job in sorted(request.jobs, key=lambda j: j.job_id)
        ]
        history_payload = [
            {
                "application_id": record.application_id,
                "candidate_id": record.candidate_id,
                "job_id": record.job_id,
                "skills_observed": list(record.skills_observed),
                "event_ts": record.event_ts,
                "outcome_positive": record.outcome_positive,
            }
            for record in sorted(application_history, key=lambda r: r.application_id)
        ]
        seed = _stable_json(
            {
                "taxonomy_version": taxonomy_version,
                "reference_ts": request.reference_ts,
                "top_k": request.top_k,
                "candidate": candidate_payload,
                "jobs": jobs_payload,
                "application_history": history_payload,
            }
        )
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()

    def _guard_against_caliber_drift(
        self,
        slate_id: str,
        taxonomy_version: str,
        taxonomy_fingerprint: str,
        input_fingerprint: str,
    ) -> dict[str, Any] | None:
        """Reject re-issuing an existing slate_id under a different caliber or changed inputs.

        Returns the existing immutable issuance row when the re-run is byte-identical
        (same caliber fingerprint AND same input fingerprint), enabling an idempotent
        no-op replay that adds no impressions, consumes no quota, and drifts nothing.
        """
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT slate_id, taxonomy_version, taxonomy_fingerprint, input_fingerprint,
                       coldstart_slots_used
                FROM slate_issuances
                WHERE slate_id = ?
                """,
                (slate_id,),
            ).fetchone()
        if row is None:
            return None
        mismatches: list[str] = []
        if str(row["taxonomy_version"]) != taxonomy_version:
            mismatches.append(
                f"taxonomy_version {row['taxonomy_version']} -> {taxonomy_version}"
            )
        if str(row["taxonomy_fingerprint"]) != taxonomy_fingerprint:
            mismatches.append("taxonomy content fingerprint differs")
        if str(row["input_fingerprint"]) != input_fingerprint:
            mismatches.append("ranking input fingerprint differs")
        if mismatches:
            raise SlateCaliberDriftError(
                f"Re-run of slate '{slate_id}' would drift: {'; '.join(mismatches)}. "
                "Issued slates are locked to their original caliber; issue a new slate_id instead."
            )
        return dict(row)

    def execute_and_record(
        self,
        request: RerankWorkflowRequest,
        application_history: Iterable[HistoricalApplicationRecord] = (),
    ) -> SlateIssuanceOutcome:
        """Run eligibility, skill alignment, bilateral scoring, fatigue/quota fusion, and WAL commit."""
        history_list = list(application_history)
        cand = request.candidate
        cand_profile = CandidateEligibilityProfile(
            candidate_id=cand.candidate_id,
            expected_salary_min_k=cand.expected_salary_min_k,
            expected_salary_max_k=cand.expected_salary_max_k,
            experience_years=cand.experience_years,
            city=cand.city,
            lat=cand.lat,
            lon=cand.lon,
            max_commute_km=cand.max_commute_km,
            accepts_relocation=cand.accepts_relocation,
            preferred_cities=cand.preferred_cities,
        )

        job_by_id = {job.job_id: job for job in request.jobs}
        elig_jobs = [
            JobEligibilityListing(
                job_id=job.job_id,
                employer_id=job.employer_id,
                salary_min_k=job.salary_min_k,
                salary_max_k=job.salary_max_k,
                exp_min_years=job.exp_min_years,
                exp_max_years=job.exp_max_years,
                city=job.city,
                lat=job.lat,
                lon=job.lon,
                work_mode=job.work_mode,
            )
            for job in request.jobs
        ]
        eligible_decisions, rejected_decisions = self.guard_service.filter_jobs(cand_profile, elig_jobs)
        eligible_pairs = [(d.job_id, job_by_id[d.job_id].employer_id) for d in eligible_decisions]

        # Pinned caliber resolution: an explicit pin wins; otherwise the version active
        # at the reference timestamp governs the whole batch deterministically.
        taxonomy_version, taxonomy_fingerprint = self._resolve_caliber(request)
        input_fingerprint = self._compute_input_fingerprint(
            request=request,
            application_history=history_list,
            taxonomy_version=taxonomy_version,
        )

        skill_queries = [
            SkillAlignmentQuery(
                candidate_id=cand.candidate_id,
                job_id=job_id,
                candidate_skills=cand.skills,
                required_skills=job_by_id[job_id].required_skills,
                preferred_skills=job_by_id[job_id].preferred_skills,
                reference_ts=request.reference_ts,
            )
            for job_id, _ in eligible_pairs
        ]
        if self.skill_service.is_versioned:
            skill_scores, resolution = self.skill_service.align_batch_versioned(
                skill_queries,
                history=history_list,
                pinned_version_id=taxonomy_version,
            )
            taxonomy_version = resolution.version_id
            taxonomy_fingerprint = resolution.fingerprint
        else:
            skill_scores = self.skill_service.align_batch(skill_queries, history=history_list)
        leaked_filtered = max((s.leaked_records_filtered for s in skill_scores.values()), default=0)

        bilateral_inputs = [
            BilateralFeatureInput(
                candidate_id=cand.candidate_id,
                job_id=job_id,
                industry=job_by_id[job_id].industry,
                role_family=job_by_id[job_id].role_family,
                apply_logit=job_by_id[job_id].apply_logit,
                reply_logit=job_by_id[job_id].reply_logit,
                skill_alignment=skill_scores[job_id].alignment_score,
                career_fit=job_by_id[job_id].career_fit,
                recruiter_responsiveness=job_by_id[job_id].recruiter_responsiveness,
                salary_attractiveness=job_by_id[job_id].salary_attractiveness,
            )
            for job_id, _ in eligible_pairs
        ]
        bilateral_scores = self.bilateral_service.score_batch(bilateral_inputs, skill_scores=skill_scores)
        ood_flagged = tuple(sorted(jid for jid, res in bilateral_scores.items() if res.is_ood))

        fatigue_map = self.fatigue_service.evaluate_candidates_jobs(
            candidate_id=cand.candidate_id,
            job_employers=eligible_pairs,
            now_ts=request.reference_ts,
        )
        quota_signals = self.quota_service.get_boost_signals(
            job_employers=eligible_pairs,
            now_ts=request.reference_ts,
        )
        relevance_map = {job_id: job_by_id[job_id].relevance_label for job_id, _ in eligible_pairs}

        slate_result: RerankSlateResult = self.rerank_service.rerank_from_signals(
            candidate_id=cand.candidate_id,
            eligible_job_employers=eligible_pairs,
            skill_scores=skill_scores,
            bilateral_scores=bilateral_scores,
            fatigue_map=fatigue_map,
            quota_signals=quota_signals,
            relevance_labels=relevance_map,
            top_k=request.top_k,
        )

        slate_id = request.slate_id or self._derive_slate_id(
            cand.candidate_id,
            request.reference_ts,
            [slot.job_id for slot in slate_result.slots],
        )

        if request.commit_state:
            # Drift guard runs before any WAL mutation so a rejected re-run leaves
            # M4/M5/M7 untouched and already-deducted quotas/exposures stay consistent.
            existing = self._guard_against_caliber_drift(
                slate_id=slate_id,
                taxonomy_version=taxonomy_version,
                taxonomy_fingerprint=taxonomy_fingerprint,
                input_fingerprint=input_fingerprint,
            )
            if existing is not None:
                # Idempotent replay of an identical batch: no new impressions, no extra
                # quota deduction, no audit mutation — the frozen issuance is returned.
                return SlateIssuanceOutcome(
                    slate_id=slate_id,
                    candidate_id=cand.candidate_id,
                    issued_ts=request.reference_ts,
                    slate=slate_result.to_dict(),
                    rejected_jobs=tuple(dec.to_dict() for dec in rejected_decisions),
                    ood_flagged_jobs=ood_flagged,
                    leaked_history_filtered=leaked_filtered,
                    impressions_written=0,
                    quota_slots_consumed={},
                    committed=True,
                    taxonomy_version=taxonomy_version,
                    taxonomy_fingerprint=taxonomy_fingerprint,
                    input_fingerprint=input_fingerprint,
                )

            # 1. Propagate impressions into M4 fatigue tracker
            impression_events = [
                ExposureEventRecord(
                    candidate_id=cand.candidate_id,
                    job_id=slot.job_id,
                    employer_id=slot.employer_id,
                    event_type="impression",
                    event_ts=request.reference_ts,
                    slate_id=slate_id,
                )
                for slot in slate_result.slots
            ]
            impressions_written = self.fatigue_service.record_batch(impression_events)

            # 2. Consume guaranteed exposure slots in M5 cold-start quota ledger
            boosted_job_ids = [slot.job_id for slot in slate_result.slots if slot.quota_boosted]
            quota_consumed = self.quota_service.record_delivered_impressions(
                boosted_job_ids,
                now_ts=request.reference_ts,
            )

            # 3. Persist immutable slate issuance and slot audit rows in M7 ledger
            self._persist_slate_audit(
                slate_id=slate_id,
                issued_ts=request.reference_ts,
                slate_result=slate_result,
                ood_flagged_count=len(ood_flagged),
                coldstart_consumed=sum(quota_consumed.values()),
                taxonomy_version=taxonomy_version,
                taxonomy_fingerprint=taxonomy_fingerprint,
                input_fingerprint=input_fingerprint,
            )
        else:
            impressions_written = 0
            quota_consumed = {}

        return SlateIssuanceOutcome(
            slate_id=slate_id,
            candidate_id=cand.candidate_id,
            issued_ts=request.reference_ts,
            slate=slate_result.to_dict(),
            rejected_jobs=tuple(dec.to_dict() for dec in rejected_decisions),
            ood_flagged_jobs=ood_flagged,
            leaked_history_filtered=leaked_filtered,
            impressions_written=impressions_written,
            quota_slots_consumed=quota_consumed,
            committed=request.commit_state,
            taxonomy_version=taxonomy_version,
            taxonomy_fingerprint=taxonomy_fingerprint,
            input_fingerprint=input_fingerprint,
        )

    def _persist_slate_audit(
        self,
        slate_id: str,
        issued_ts: float,
        slate_result: RerankSlateResult,
        ood_flagged_count: int,
        coldstart_consumed: int,
        taxonomy_version: str,
        taxonomy_fingerprint: str,
        input_fingerprint: str,
    ) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO slate_issuances (
                    slate_id, candidate_id, issued_ts, requested_k, returned_k,
                    eligible_count, coldstart_slots_used, ood_flagged_count, metrics_json,
                    taxonomy_version, taxonomy_fingerprint, input_fingerprint
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    slate_id,
                    slate_result.candidate_id,
                    float(issued_ts),
                    slate_result.requested_k,
                    len(slate_result.slots),
                    slate_result.eligible_count,
                    int(coldstart_consumed),
                    int(ood_flagged_count),
                    json.dumps(slate_result.metrics.to_dict(), sort_keys=True),
                    taxonomy_version,
                    taxonomy_fingerprint,
                    input_fingerprint,
                ),
            )
            conn.execute("DELETE FROM slate_slot_audits WHERE slate_id = ?", (slate_id,))
            conn.executemany(
                """
                INSERT INTO slate_slot_audits (
                    slate_id, rank_position, job_id, employer_id,
                    bilateral_prob, fatigue_multiplier, quota_boosted, rrf_score,
                    taxonomy_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        slate_id,
                        slot.rank_position,
                        slot.job_id,
                        slot.employer_id,
                        slot.bilateral_prob,
                        slot.fatigue_multiplier,
                        1 if slot.quota_boosted else 0,
                        slot.rrf_score,
                        taxonomy_version,
                    )
                    for slot in slate_result.slots
                ],
            )

    def reconcile(self) -> ReconciliationAuditReport:
        """Verify conservation and cross-table integrity across M4, M5, and M7."""
        discrepancies: list[str] = []
        with self.db.transaction() as conn:
            iss_row = conn.execute(
                """
                SELECT COUNT(*) AS slates,
                       COALESCE(SUM(returned_k), 0) AS returned_sum,
                       COALESCE(SUM(coldstart_slots_used), 0) AS cold_used_sum
                FROM slate_issuances
                """
            ).fetchone()
            audit_row = conn.execute(
                """
                SELECT COUNT(*) AS audits,
                       COALESCE(SUM(quota_boosted), 0) AS boosted_audits
                FROM slate_slot_audits
                """
            ).fetchone()
            imp_row = conn.execute(
                """
                SELECT COUNT(*) AS linked_imps
                FROM exposure_impressions
                WHERE slate_id != '' AND event_type = 'impression'
                """
            ).fetchone()
            caliber_row = conn.execute(
                """
                SELECT COUNT(*) AS caliber_mismatches
                FROM slate_slot_audits a
                JOIN slate_issuances s ON s.slate_id = a.slate_id
                WHERE a.taxonomy_version != s.taxonomy_version
                """
            ).fetchone()

        total_slates = int(iss_row["slates"])
        returned_sum = int(iss_row["returned_sum"])
        cold_used_sum = int(iss_row["cold_used_sum"])
        total_audits = int(audit_row["audits"])
        boosted_audits = int(audit_row["boosted_audits"])
        linked_imps = int(imp_row["linked_imps"])
        caliber_mismatches = int(caliber_row["caliber_mismatches"])

        quota_status = self.quota_service.get_ledger_status()

        if returned_sum != total_audits:
            discrepancies.append(f"returned_k_sum({returned_sum})!=slot_audits({total_audits})")
        if total_audits != linked_imps:
            discrepancies.append(f"slot_audits({total_audits})!=slate_linked_impressions({linked_imps})")
        if cold_used_sum > quota_status.total_delivered_slots:
            discrepancies.append(
                f"coldstart_slots_used({cold_used_sum})>quota_delivered({quota_status.total_delivered_slots})"
            )
        if boosted_audits != cold_used_sum:
            discrepancies.append(f"boosted_audits({boosted_audits})!=coldstart_slots_used({cold_used_sum})")
        if quota_status.total_delivered_slots + quota_status.total_remaining_slots != quota_status.total_target_slots:
            discrepancies.append("quota_delivered+remaining!=quota_target")
        if caliber_mismatches != 0:
            discrepancies.append(f"slot_audits_taxonomy_mismatch({caliber_mismatches})")

        return ReconciliationAuditReport(
            consistent=not discrepancies,
            total_slates=total_slates,
            total_slot_audits=total_audits,
            slate_linked_impressions=linked_imps,
            coldstart_slots_audited=cold_used_sum,
            quota_total_target=quota_status.total_target_slots,
            quota_total_delivered=quota_status.total_delivered_slots,
            quota_total_remaining=quota_status.total_remaining_slots,
            discrepancies=tuple(discrepancies),
        )
