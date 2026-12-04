"""Unit tests for temporal skill taxonomy versioning (TRAP-61/62/63/64).

Covers:
* TRAP-61: synonym merge counts synonymous skills inside one delivery only once.
* TRAP-62: pre-rename applications keep their contemporaneous caliber interpretation;
  a new version never retroactively rewrites historical deliveries.
* TRAP-63: issued slates are locked to their pinned taxonomy version; a caliber
  switch on an existing slate is rejected while identical replay is idempotent.
* TRAP-64: same-batch re-runs produce identical IDF weights and slates (no drift).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase, load_policy_config
from job_bilateral_rerank.match_outcome_ledger.contracts import (
    CandidateRequestSpec,
    JobCandidateListing,
    RerankWorkflowRequest,
)
from job_bilateral_rerank.match_outcome_ledger.reconciliation_orchestrator import (
    SlateCaliberDriftError,
)
from job_bilateral_rerank.match_outcome_ledger.service import MatchOutcomeLedgerService
from job_bilateral_rerank.skill_graph_aligner.contracts import (
    HistoricalApplicationRecord,
    SkillAlignmentQuery,
)
from job_bilateral_rerank.skill_graph_aligner.service import SkillGraphAlignerService
from job_bilateral_rerank.skill_graph_aligner.version_registry import TaxonomyVersionRegistry
from job_bilateral_rerank.skill_graph_aligner.versioned_taxonomy import TaxonomyVersion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERSIONED_POLICY = PROJECT_ROOT / "configs" / "bilateral_policy_versioned.json"
SCENARIO_DATA = PROJECT_ROOT / "sample_data" / "taxonomy_upgrade_scenario.json"

V1_TS = 1_764_600_000.0
V2_EFFECTIVE = 1_764_720_000.0
V2_TS = 1_764_820_800.0


def _load_versioned_service() -> SkillGraphAlignerService:
    config = json.loads(VERSIONED_POLICY.read_text(encoding="utf-8"))
    return SkillGraphAlignerService.from_config(config)


def _scenario_payload() -> dict:
    return json.loads(SCENARIO_DATA.read_text(encoding="utf-8"))


def _history(payload: dict) -> list[HistoricalApplicationRecord]:
    return [
        HistoricalApplicationRecord(
            application_id=str(item["application_id"]),
            candidate_id=str(item["candidate_id"]),
            job_id=str(item["job_id"]),
            skills_observed=tuple(str(s) for s in item["skills_observed"]),
            event_ts=float(item["event_ts"]),
            outcome_positive=bool(item.get("outcome_positive", False)),
        )
        for item in payload["application_history"]
    ]


class TestTaxonomyVersionRegistry(unittest.TestCase):
    def test_temporal_resolution_picks_newest_effective_version(self) -> None:
        service = _load_versioned_service()
        self.assertTrue(service.is_versioned)
        self.assertEqual(service.resolve_caliber(V1_TS).version_id, "taxonomy_2026_v1")
        self.assertEqual(service.resolve_caliber(V2_EFFECTIVE).version_id, "taxonomy_2026_v2")
        self.assertEqual(service.resolve_caliber(V2_TS).version_id, "taxonomy_2026_v2")

    def test_fingerprint_is_stable_and_distinct_across_versions(self) -> None:
        service = _load_versioned_service()
        fp_v1 = service.caliber_fingerprint("taxonomy_2026_v1")
        fp_v2 = service.caliber_fingerprint("taxonomy_2026_v2")
        self.assertEqual(len(fp_v1), 64)
        self.assertNotEqual(fp_v1, fp_v2)
        # Recomputing must be deterministic.
        self.assertEqual(fp_v2, service.caliber_fingerprint("taxonomy_2026_v2"))

    def test_synonym_and_rename_canonicalization_is_version_scoped(self) -> None:
        service = _load_versioned_service()
        v1 = service.get_version("taxonomy_2026_v1")
        v2 = service.get_version("taxonomy_2026_v2")
        # v1 treats tf1 and tensorflow as distinct tokens.
        self.assertEqual(v1.canonicalize("tf1"), "tf1")
        self.assertEqual(v1.canonicalize("tensorflow"), "tensorflow")
        # v2 merges the synonym and applies the rename to the canonical token.
        self.assertEqual(v2.canonicalize("tf1"), "tensorflow")
        self.assertEqual(v2.canonicalize("tensorflow"), "tensorflow")
        self.assertEqual(v2.canonicalize("k8s"), "kubernetes")
        self.assertEqual(v2.canonicalize("kubernetes"), "kubernetes")

    def test_unknown_skill_preserves_its_token(self) -> None:
        service = _load_versioned_service()
        v2 = service.get_version("taxonomy_2026_v2")
        self.assertEqual(v2.canonicalize("rust"), "rust")


class TestTrap61SynonymMergeCountedOnce(unittest.TestCase):
    def test_two_synonym_skills_in_one_delivery_count_once(self) -> None:
        service = _load_versioned_service()
        payload = _scenario_payload()
        history = _history(payload)
        snapshot = service.build_versioned_idf_snapshot(history, V2_TS)
        v2_table = snapshot.table_for("taxonomy_2026_v2")

        # app_v2_01 carries [tensorflow, tf1, python]; after synonym collapse it must
        # contribute tensorflow only once — tensorflow appears in 1 of 2 v2 docs.
        idf = v2_table.idf_table
        self.assertNotIn("tf1", idf, "synonym token must be merged away in v2")
        self.assertIn("tensorflow", idf)
        # Two v2 events each contain a synonym pair -> 2 collapsed occurrences.
        self.assertEqual(v2_table.synonym_collapsed_occurrences, 2)
        self.assertEqual(v2_table.corpus_size, 2)
        # tensorflow document frequency is 1 (app_v2_01 only), never double counted.
        import math

        expected_tf = math.log((2 + 1.0) / (1 + 1.0)) + 1.0
        self.assertAlmostEqual(idf["tensorflow"], expected_tf, places=6)

    def test_v1_keeps_synonyms_as_distinct_skills(self) -> None:
        service = _load_versioned_service()
        history = _history(_scenario_payload())
        snapshot = service.build_versioned_idf_snapshot(history, V2_TS)
        v1_table = snapshot.table_for("taxonomy_2026_v1")
        # Under v1, tf1 and tensorflow remain separate vocabulary entries.
        self.assertIn("tf1", v1_table.idf_table)
        self.assertIn("tensorflow", v1_table.idf_table)
        self.assertEqual(v1_table.synonym_collapsed_occurrences, 0)


class TestTrap62HistoricalInterpretationNotRewritten(unittest.TestCase):
    def test_pre_upgrade_events_are_explained_under_v1_only(self) -> None:
        service = _load_versioned_service()
        history = _history(_scenario_payload())
        snapshot = service.build_versioned_idf_snapshot(history, V2_TS)
        v1_table = snapshot.table_for("taxonomy_2026_v1")
        v2_table = snapshot.table_for("taxonomy_2026_v2")

        # The three events before effective_ts stay assigned to v1 corpus.
        self.assertEqual(v1_table.events_assigned, 3)
        # The two post-upgrade events go to v2; the future leak is filtered.
        self.assertEqual(v2_table.events_assigned, 2)
        self.assertEqual(snapshot.leaked_records_filtered, 1)
        # The old v1 delivery containing tf1 must never appear renamed in any v2 table.
        self.assertNotIn("tf1", v2_table.idf_table)

    def test_adding_a_later_version_does_not_change_v1_idf_weights(self) -> None:
        service = _load_versioned_service()
        history = _history(_scenario_payload())
        before = service.build_versioned_idf_snapshot(history, V2_TS)
        v1_before = dict(before.table_for("taxonomy_2026_v1").idf_table)

        # Re-snapshot after additional v2 events: v1 weights must remain identical.
        extended_history = history + [
            HistoricalApplicationRecord(
                "app_v2_late", "cand_late", "job_x", ("tensorflow", "tf1"), V2_TS - 100.0, True
            )
        ]
        after = service.build_versioned_idf_snapshot(extended_history, V2_TS)
        v1_after = dict(after.table_for("taxonomy_2026_v1").idf_table)
        self.assertEqual(v1_before, v1_after)

    def test_pinned_v1_scoring_differs_from_v2_for_synonym_pair(self) -> None:
        service = _load_versioned_service()
        query = SkillAlignmentQuery(
            candidate_id="cand_x",
            job_id="job_tf_platform_01",
            candidate_skills={"python": 1.1, "tensorflow": 1.1},
            required_skills=("python", "tensorflow", "tf1"),
            preferred_skills=(),
            reference_ts=V2_TS,
        )
        v1_score = service.align_pair_pinned(query, "taxonomy_2026_v1")
        v2_score = service.align_pair_pinned(query, "taxonomy_2026_v2")
        # v1: tf1 is a separate sibling skill, so it only earns taxonomy partial credit.
        self.assertIn("tf1", v1_score.matched_taxonomy)
        self.assertNotIn("tf1", v1_score.matched_exact)
        # v2: the synonym merge turns tf1 into an exact tensorflow match with full coverage.
        self.assertNotIn("tf1", v2_score.matched_taxonomy)
        self.assertNotIn("tf1", v2_score.missing_required)
        self.assertEqual(v2_score.required_coverage, 1.0)
        self.assertGreater(v2_score.required_coverage, v1_score.required_coverage)

    def test_pure_rename_is_counted_under_new_version_only(self) -> None:
        # A rename mapping without a synonym group must still move the token, and the
        # rename occurrence is auditable; the pre-upgrade event stays on the old token.
        from job_bilateral_rerank.skill_graph_aligner.contracts import TaxonomyPolicy
        from job_bilateral_rerank.skill_graph_aligner.versioned_idf_engine import (
            VersionedTaxonomyIdfEngine,
        )
        from job_bilateral_rerank.skill_graph_aligner.version_registry import (
            TaxonomyVersionRegistry,
        )
        from job_bilateral_rerank.skill_graph_aligner.versioned_taxonomy import (
            TaxonomyVersion,
        )

        old_policy = TaxonomyPolicy(nodes={})
        new_policy = TaxonomyPolicy(nodes={})
        versions = [
            TaxonomyVersion("rv1", 0.0, old_policy),
            TaxonomyVersion(
                "rv2",
                100.0,
                new_policy,
                renames={"legacy_ml": "modern_ml"},
            ),
        ]
        registry = TaxonomyVersionRegistry(versions)
        engine = VersionedTaxonomyIdfEngine(registry)
        history = [
            HistoricalApplicationRecord("h_old", "c1", "j1", ("legacy_ml",), 50.0),
            HistoricalApplicationRecord("h_new", "c2", "j2", ("legacy_ml",), 150.0),
        ]
        snapshot = engine.build_snapshot(history, reference_ts=200.0)
        old_table = snapshot.table_for("rv1")
        new_table = snapshot.table_for("rv2")
        self.assertIn("legacy_ml", old_table.idf_table)
        self.assertNotIn("legacy_ml", new_table.idf_table)
        self.assertIn("modern_ml", new_table.idf_table)
        self.assertEqual(new_table.rename_applied_occurrences, 1)
        self.assertEqual(old_table.rename_applied_occurrences, 0)


class TestTrap63SlateCaliberLocking(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "caliber.sqlite3")
        self.service = MatchOutcomeLedgerService.from_paths(
            self.db_path, str(VERSIONED_POLICY)
        )
        payload = _scenario_payload()
        self.payload = payload
        self.candidate = CandidateRequestSpec.from_dict(payload["candidate"])
        self.jobs = tuple(JobCandidateListing.from_dict(item) for item in payload["jobs"])
        self.history = _history(payload)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _request(self, ts: float, slate_id: str, pinned: str | None = None) -> RerankWorkflowRequest:
        return RerankWorkflowRequest(
            candidate=self.candidate,
            jobs=self.jobs,
            reference_ts=ts,
            top_k=5,
            commit_state=True,
            slate_id=slate_id,
            pinned_taxonomy_version=pinned,
        )

    def test_issued_slates_are_pinned_to_their_resolved_caliber(self) -> None:
        v1_outcome = self.service.recommend_and_commit(
            self._request(V1_TS, "locked_slate_v1"), application_history=self.history
        )
        v2_outcome = self.service.recommend_and_commit(
            self._request(V2_TS, "locked_slate_v2"), application_history=self.history
        )
        self.assertEqual(v1_outcome.taxonomy_version, "taxonomy_2026_v1")
        self.assertEqual(v2_outcome.taxonomy_version, "taxonomy_2026_v2")
        self.assertNotEqual(v1_outcome.taxonomy_fingerprint, v2_outcome.taxonomy_fingerprint)

        stored = {row["slate_id"]: row for row in self.service.list_slate_history()}
        self.assertEqual(stored["locked_slate_v1"]["taxonomy_version"], "taxonomy_2026_v1")
        self.assertEqual(stored["locked_slate_v2"]["taxonomy_version"], "taxonomy_2026_v2")

    def test_switching_caliber_on_existing_slate_is_rejected_without_state_mutation(self) -> None:
        self.service.recommend_and_commit(
            self._request(V1_TS, "frozen_slate"), application_history=self.history
        )
        audits_before = self.service.db.table_counts()
        with self.assertRaises(SlateCaliberDriftError):
            self.service.recommend_and_commit(
                self._request(V2_TS, "frozen_slate", pinned="taxonomy_2026_v2"),
                application_history=self.history,
            )
        audits_after = self.service.db.table_counts()
        self.assertEqual(audits_before, audits_after)

    def test_identical_replay_is_idempotent_and_adds_no_impressions(self) -> None:
        first = self.service.recommend_and_commit(
            self._request(V2_TS, "replay_slate"), application_history=self.history
        )
        self.assertGreater(first.impressions_written, 0)
        second = self.service.recommend_and_commit(
            self._request(V2_TS, "replay_slate"), application_history=self.history
        )
        self.assertEqual(second.impressions_written, 0)
        self.assertEqual(second.quota_slots_consumed, {})
        self.assertEqual(first.input_fingerprint, second.input_fingerprint)
        self.assertEqual(
            [s["job_id"] for s in first.slate["slots"]],
            [s["job_id"] for s in second.slate["slots"]],
        )
        report = self.service.reconcile_ledger()
        self.assertTrue(report.consistent, report.discrepancies)

    def test_caliber_audit_flags_jobs_ranked_under_both_versions(self) -> None:
        self.service.recommend_and_commit(
            self._request(V1_TS, "audit_slate_v1"), application_history=self.history
        )
        self.service.recommend_and_commit(
            self._request(V2_TS, "audit_slate_v2"), application_history=self.history
        )
        report = self.service.caliber_audit_report()
        self.assertTrue(report["consistent"])
        multi = {item["job_id"]: item["calibers"] for item in report["jobs_ranked_under_multiple_calibers"]}
        self.assertIn("job_tf_platform_01", multi)
        self.assertEqual(
            sorted(multi["job_tf_platform_01"]),
            ["taxonomy_2026_v1", "taxonomy_2026_v2"],
        )


class TestTrap64DeterministicRerunNoDrift(unittest.TestCase):
    def test_same_batch_rerun_produces_identical_weights_and_slate(self) -> None:
        service = _load_versioned_service()
        history = _history(_scenario_payload())
        snap_a = service.build_versioned_idf_snapshot(history, V2_TS)
        snap_b = service.build_versioned_idf_snapshot(history, V2_TS)
        self.assertEqual(
            [t.to_dict() for t in snap_a.tables],
            [t.to_dict() for t in snap_b.tables],
        )

    def test_input_change_on_same_slate_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "drift.sqlite3")
            service = MatchOutcomeLedgerService.from_paths(db_path, str(VERSIONED_POLICY))
            payload = _scenario_payload()
            candidate = CandidateRequestSpec.from_dict(payload["candidate"])
            jobs = tuple(JobCandidateListing.from_dict(item) for item in payload["jobs"])
            history = _history(payload)
            base = RerankWorkflowRequest(
                candidate=candidate,
                jobs=jobs,
                reference_ts=V2_TS,
                top_k=5,
                commit_state=True,
                slate_id="input_drift_slate",
            )
            service.recommend_and_commit(base, application_history=history)

            mutated_jobs = tuple(
                JobCandidateListing.from_dict(
                    {**item, "apply_logit": float(item["apply_logit"]) + 0.5}
                )
                for item in payload["jobs"]
            )
            changed = RerankWorkflowRequest(
                candidate=candidate,
                jobs=mutated_jobs,
                reference_ts=V2_TS,
                top_k=5,
                commit_state=True,
                slate_id="input_drift_slate",
            )
            with self.assertRaises(SlateCaliberDriftError):
                service.recommend_and_commit(changed, application_history=history)


class TestLegacyConfigBackwardCompatibility(unittest.TestCase):
    def test_single_version_config_keeps_legacy_behavior(self) -> None:
        config = load_policy_config()
        registry = TaxonomyVersionRegistry.from_config(config)
        self.assertEqual(len(registry.versions), 1)
        service = SkillGraphAlignerService.from_config(config)
        self.assertFalse(service.is_versioned)
        self.assertEqual(
            service.resolve_caliber(1_764_820_800.0).version_id,
            registry.versions[0].version_id,
        )


if __name__ == "__main__":
    unittest.main()
