"""Command-line interface for bilateral job reranking, fatigue tracking, and quota reconciliation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase, load_policy_config
from job_bilateral_rerank.exposure_fatigue_decay.contracts import ExposureEventRecord
from job_bilateral_rerank.match_outcome_ledger.contracts import (
    CandidateRequestSpec,
    JobCandidateListing,
    RerankWorkflowRequest,
)
from job_bilateral_rerank.match_outcome_ledger.service import MatchOutcomeLedgerService
from job_bilateral_rerank.skill_graph_aligner.contracts import HistoricalApplicationRecord


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_db_path() -> str:
    return os.environ.get("BILATERAL_DB_PATH") or str(Path(tempfile.gettempdir()) / "job_bilateral_rerank.sqlite3")


def _load_json_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_history(raw_items: list[dict[str, Any]]) -> list[HistoricalApplicationRecord]:
    return [
        HistoricalApplicationRecord(
            application_id=str(item["application_id"]),
            candidate_id=str(item["candidate_id"]),
            job_id=str(item["job_id"]),
            skills_observed=tuple(str(s) for s in (item.get("skills_observed") or ())),
            event_ts=float(item["event_ts"]),
            outcome_positive=bool(item.get("outcome_positive", False)),
        )
        for item in raw_items
    ]


def run_demo_scenario(db_path: str | None = None, policy_path: str | None = None) -> dict[str, Any]:
    """Execute multi-round normal reranking demonstrating fatigue decay, quota consumption, and reconciliation."""
    sample_path = _project_root() / "sample_data" / "candidates_jobs_normal.json"
    data = _load_json_file(sample_path)
    owns_temp = db_path is None
    if owns_temp:
        tmp = tempfile.NamedTemporaryFile(prefix="bilateral_demo_", suffix=".sqlite3", delete=False)
        tmp.close()
        resolved_db = tmp.name
    else:
        resolved_db = db_path

    try:
        service = MatchOutcomeLedgerService.from_paths(resolved_db, policy_path)
        ref_ts = float(data["reference_ts"])
        jobs = tuple(JobCandidateListing.from_dict(item) for item in data["jobs"])
        history = _parse_history(data.get("application_history") or [])
        job_employers = {j.job_id: j.employer_id for j in jobs}

        plan = service.quota_service.plan_conserved_budget(
            run_id="demo_budget_run_01",
            job_employers=job_employers,
            weights=data["cold_start_weights"],
            total_budget=int(data["cold_start_batch_budget"]),
            deadline_ts=float(data["quota_deadline_ts"]),
            now_ts=ref_ts,
        )

        cand = CandidateRequestSpec.from_dict(data["candidates"][0])
        round_one = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand,
                jobs=jobs,
                reference_ts=ref_ts,
                top_k=5,
                commit_state=True,
                slate_id="demo_slate_round_1",
            ),
            application_history=history,
        )

        # Simulate repeated unclicked exposures on top job so fatigue visibly shifts round 2
        if round_one.slate["slots"]:
            top_slot = round_one.slate["slots"][0]
            service.fatigue_service.record_batch(
                (
                    ExposureEventRecord(
                        candidate_id=cand.candidate_id,
                        job_id=top_slot["job_id"],
                        employer_id=top_slot["employer_id"],
                        event_type="skip",
                        event_ts=ref_ts + 300.0,
                    ),
                    ExposureEventRecord(
                        candidate_id=cand.candidate_id,
                        job_id=top_slot["job_id"],
                        employer_id=top_slot["employer_id"],
                        event_type="skip",
                        event_ts=ref_ts + 600.0,
                    ),
                )
            )

        round_two = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand,
                jobs=jobs,
                reference_ts=ref_ts + 900.0,
                top_k=5,
                commit_state=True,
                slate_id="demo_slate_round_2",
            ),
            application_history=history,
        )

        reconciliation = service.reconcile_ledger()
        quota_after = service.quota_service.get_ledger_status()
        return {
            "mode": "demo",
            "journal_mode": service.db.journal_mode(),
            "quota_plan": plan.to_dict(),
            "round_one": round_one.to_dict(),
            "round_two": round_two.to_dict(),
            "quota_status_after": quota_after.to_dict(),
            "reconciliation": reconciliation.to_dict(),
        }
    finally:
        if owns_temp:
            for suffix in ("", "-wal", "-shm"):
                candidate_file = Path(f"{resolved_db}{suffix}")
                if candidate_file.exists():
                    candidate_file.unlink()


def run_degraded_scenario(db_path: str | None = None, policy_path: str | None = None) -> dict[str, Any]:
    """Execute degraded edge cases covering extreme logits, OOD roles, half-open boundaries, and zero-eligible."""
    sample_path = _project_root() / "sample_data" / "degraded_edge_cases.json"
    data = _load_json_file(sample_path)
    owns_temp = db_path is None
    if owns_temp:
        tmp = tempfile.NamedTemporaryFile(prefix="bilateral_degraded_", suffix=".sqlite3", delete=False)
        tmp.close()
        resolved_db = tmp.name
    else:
        resolved_db = db_path

    try:
        service = MatchOutcomeLedgerService.from_paths(resolved_db, policy_path)
        ref_ts = float(data["reference_ts"])
        jobs = tuple(JobCandidateListing.from_dict(item) for item in data["jobs"])

        cand_edge = CandidateRequestSpec.from_dict(data["candidate_degraded"])
        edge_outcome = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand_edge,
                jobs=jobs,
                reference_ts=ref_ts,
                top_k=5,
                commit_state=True,
                slate_id="degraded_edge_slate",
            )
        )

        cand_empty = CandidateRequestSpec.from_dict(data["candidate_zero_eligible"])
        empty_outcome = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand_empty,
                jobs=jobs,
                reference_ts=ref_ts,
                top_k=5,
                commit_state=True,
                slate_id="degraded_empty_slate",
            )
        )

        reconciliation = service.reconcile_ledger()
        return {
            "mode": "degraded",
            "edge_outcome": edge_outcome.to_dict(),
            "empty_eligible_outcome": empty_outcome.to_dict(),
            "reconciliation": reconciliation.to_dict(),
        }
    finally:
        if owns_temp:
            for suffix in ("", "-wal", "-shm"):
                candidate_file = Path(f"{resolved_db}{suffix}")
                if candidate_file.exists():
                    candidate_file.unlink()


def _versioned_policy_path() -> Path:
    return _project_root() / "configs" / "bilateral_policy_versioned.json"


def run_taxonomy_upgrade_scenario(db_path: str | None = None) -> dict[str, Any]:
    """Demonstrate temporal skill-caliber governance across a v1 -> v2 upgrade.

    Scenario guarantees exercised here:
    * synonym merge counts two synonymous skills inside one delivery only once;
    * pre-rename deliveries keep their v1 interpretation (no retroactive rewrite);
    * slates issued before the upgrade stay locked on v1 after v2 goes live;
    * the same job appears in both calibers with an explicit per-slate version tag;
    * a same-batch re-run is byte-identical, while a caliber switch is rejected.
    """
    sample_path = _project_root() / "sample_data" / "taxonomy_upgrade_scenario.json"
    data = _load_json_file(sample_path)
    owns_temp = db_path is None
    if owns_temp:
        tmp = tempfile.NamedTemporaryFile(prefix="taxonomy_upgrade_", suffix=".sqlite3", delete=False)
        tmp.close()
        resolved_db = tmp.name
    else:
        resolved_db = db_path

    try:
        service = MatchOutcomeLedgerService.from_paths(resolved_db, str(_versioned_policy_path()))
        jobs = tuple(JobCandidateListing.from_dict(item) for item in data["jobs"])
        history = _parse_history(data.get("application_history") or [])
        v1_ts = float(data["v1_reference_ts"])
        v2_ts = float(data["v2_reference_ts"])
        candidate = CandidateRequestSpec.from_dict(data["candidate"])

        # 1. IDF snapshot split by contemporaneous caliber (temporal interpretation).
        idf_snapshot_v2 = service.skill_service.build_versioned_idf_snapshot(history, v2_ts)

        # 2. Issue a v1 slate BEFORE the new caliber is effective, then lock it.
        v1_outcome = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=candidate,
                jobs=jobs,
                reference_ts=v1_ts,
                top_k=5,
                commit_state=True,
                slate_id="tax_upgrade_slate_v1",
            ),
            application_history=history,
        )

        # 3. After go-live, issue a v2 slate for the same candidate and same job pool.
        v2_outcome = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=candidate,
                jobs=jobs,
                reference_ts=v2_ts,
                top_k=5,
                commit_state=True,
                slate_id="tax_upgrade_slate_v2",
            ),
            application_history=history,
        )

        # 4. Deterministic same-batch re-run of the v2 slate must be identical.
        v2_rerun = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=candidate,
                jobs=jobs,
                reference_ts=v2_ts,
                top_k=5,
                commit_state=True,
                slate_id="tax_upgrade_slate_v2",
            ),
            application_history=history,
        )

        # 5. Attempting to re-issue the old v1 slate under v2 must be rejected.
        drift_error: str | None = None
        try:
            service.recommend_and_commit(
                RerankWorkflowRequest(
                    candidate=candidate,
                    jobs=jobs,
                    reference_ts=v2_ts,
                    top_k=5,
                    commit_state=True,
                    slate_id="tax_upgrade_slate_v1",
                    pinned_taxonomy_version="taxonomy_2026_v2",
                ),
                application_history=history,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as an auditable string
            drift_error = f"{type(exc).__name__}: {exc}"

        reconciliation = service.reconcile_ledger()
        caliber_audit = service.caliber_audit_report()
        return {
            "mode": "taxonomy_upgrade",
            "journal_mode": service.db.journal_mode(),
            "taxonomy_registry": service.list_taxonomy_versions(),
            "idf_snapshot_at_v2": idf_snapshot_v2.to_dict(),
            "v1_slate": v1_outcome.to_dict(),
            "v2_slate": v2_outcome.to_dict(),
            "v2_rerun_identical": (
                v2_rerun.input_fingerprint == v2_outcome.input_fingerprint
                and v2_rerun.taxonomy_fingerprint == v2_outcome.taxonomy_fingerprint
                and [slot["job_id"] for slot in v2_rerun.slate["slots"]]
                == [slot["job_id"] for slot in v2_outcome.slate["slots"]]
            ),
            "drift_guard_rejection": drift_error,
            "reconciliation": reconciliation.to_dict(),
            "caliber_audit": caliber_audit,
        }
    finally:
        if owns_temp:
            for suffix in ("", "-wal", "-shm"):
                candidate_file = Path(f"{resolved_db}{suffix}")
                if candidate_file.exists():
                    candidate_file.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-bilateral-rerank",
        description="Bilateral candidate-job reranking, fatigue suppression, and quota ledger CLI.",
    )
    parser.add_argument("--db", default=None, help="Path to SQLite WAL database file.")
    parser.add_argument("--policy", default=None, help="Path to bilateral policy JSON config.")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run normal multi-round bilateral rerank and reconciliation demo.")
    sub.add_parser("degraded", help="Run degraded edge-case suite (extreme logits, OOD, boundary, empty).")

    p_rerank = sub.add_parser("rerank", help="Rerank candidate-job JSON payload file.")
    p_rerank.add_argument("--input", required=True, help="JSON file with candidate, jobs, and optional history.")
    p_rerank.add_argument("--top-k", type=int, default=5)
    p_rerank.add_argument("--no-commit", action="store_true")
    p_rerank.add_argument(
        "--taxonomy-version",
        default=None,
        help="Pin an explicit taxonomy version_id; defaults to the version active at reference_ts.",
    )

    p_exp = sub.add_parser("record-exposure", help="Record an exposure or feedback event into M4.")
    p_exp.add_argument("--candidate-id", required=True)
    p_exp.add_argument("--job-id", required=True)
    p_exp.add_argument("--employer-id", required=True)
    p_exp.add_argument("--event-type", required=True, choices=("impression", "skip", "click", "apply"))
    p_exp.add_argument("--event-ts", type=float, default=None)

    sub.add_parser("quota-status", help="Inspect current cold-start employer quota ledger.")
    sub.add_parser("reconcile", help="Reconcile slate ledger, fatigue impressions, and quota balances.")
    sub.add_parser(
        "taxonomy-versions",
        help="List frozen skill taxonomy caliber versions and their content fingerprints.",
    )
    sub.add_parser(
        "taxonomy-audit",
        help="Reconcile issued slates against their pinned taxonomy calibers.",
    )
    sub.add_parser(
        "taxonomy-upgrade",
        help="Run the skill caliber upgrade scenario (synonym merge, rename, slate pinning, drift guard).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo_scenario(db_path=args.db, policy_path=args.policy)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        payload = run_degraded_scenario(db_path=args.db, policy_path=args.policy)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "taxonomy-upgrade":
        payload = run_taxonomy_upgrade_scenario(db_path=args.db)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    db_path = args.db or _default_db_path()
    service = MatchOutcomeLedgerService.from_paths(db_path, args.policy)

    if args.command == "rerank":
        raw = _load_json_file(args.input)
        cand_raw = raw.get("candidate") or (raw.get("candidates") or [{}])[0]
        cand = CandidateRequestSpec.from_dict(cand_raw)
        jobs = tuple(JobCandidateListing.from_dict(item) for item in (raw.get("jobs") or ()))
        history = _parse_history(raw.get("application_history") or [])
        ref_ts = float(raw.get("reference_ts", time.time()))
        outcome = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand,
                jobs=jobs,
                reference_ts=ref_ts,
                top_k=args.top_k,
                commit_state=not args.no_commit,
                pinned_taxonomy_version=args.taxonomy_version,
            ),
            application_history=history,
        )
        print(json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "record-exposure":
        event = ExposureEventRecord(
            candidate_id=args.candidate_id,
            job_id=args.job_id,
            employer_id=args.employer_id,
            event_type=args.event_type,
            event_ts=float(args.event_ts if args.event_ts is not None else time.time()),
        )
        written = service.record_feedback_event(event)
        print(json.dumps({"written": written, "candidate_id": event.candidate_id, "job_id": event.job_id}))
        return 0

    if args.command == "quota-status":
        status = service.quota_service.get_ledger_status()
        print(json.dumps(status.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "reconcile":
        report = service.reconcile_ledger()
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "taxonomy-versions":
        print(
            json.dumps(
                {
                    "current_version": service.skill_service.registry.current_version_id,
                    "is_versioned": service.skill_service.is_versioned,
                    "versions": service.list_taxonomy_versions(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "taxonomy-audit":
        print(json.dumps(service.caliber_audit_report(), ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
