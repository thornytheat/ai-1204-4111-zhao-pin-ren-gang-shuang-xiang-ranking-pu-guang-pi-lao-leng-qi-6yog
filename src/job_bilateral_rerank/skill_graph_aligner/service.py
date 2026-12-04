"""Public service facade for M1 skill graph alignment.

Supports two operating modes:

* Legacy mode (single implicit taxonomy version): the original leakage-free
  IDF and taxonomy alignment behavior, byte-compatible with prior releases.
* Versioned mode (``taxonomy_versions`` present in config): temporal caliber
  resolution.  Each historical event is interpreted under the version active
  at its own timestamp; each scoring query runs against a pinned version so
  already-issued slates remain locked to the caliber they were issued under.
"""

from __future__ import annotations

from typing import Any, Iterable

from job_bilateral_rerank.skill_graph_aligner.contracts import (
    HistoricalApplicationRecord,
    SkillAlignmentQuery,
    SkillAlignmentScore,
    TaxonomyPolicy,
)
from job_bilateral_rerank.skill_graph_aligner.taxonomy_idf_engine import (
    TaxonomyIdfEngine,
    normalize_skill_token,
)
from job_bilateral_rerank.skill_graph_aligner.version_registry import (
    TaxonomyVersionRegistry,
)
from job_bilateral_rerank.skill_graph_aligner.versioned_idf_engine import (
    VersionedIdfSnapshot,
    VersionedTaxonomyIdfEngine,
)
from job_bilateral_rerank.skill_graph_aligner.versioned_taxonomy import (
    TaxonomyVersion,
    VersionResolution,
)


class SkillGraphAlignerService:
    """High-level service aligning candidate skill graphs to target jobs."""

    def __init__(self, policy: TaxonomyPolicy) -> None:
        self.policy = policy
        self._engine = TaxonomyIdfEngine(policy)
        self._registry: TaxonomyVersionRegistry | None = None
        self._versioned_engine: VersionedTaxonomyIdfEngine | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SkillGraphAlignerService":
        registry = TaxonomyVersionRegistry.from_config(config)
        # The legacy engine keeps the earliest caliber to preserve old behavior.
        service = cls(registry.versions[0].policy)
        if len(registry.versions) > 1 or "taxonomy_versions" in config:
            service._registry = registry
            service._versioned_engine = VersionedTaxonomyIdfEngine(registry)
        else:
            service._registry = registry
        return service

    # ------------------------------------------------------------------
    # Versioned caliber accessors
    # ------------------------------------------------------------------
    @property
    def registry(self) -> TaxonomyVersionRegistry:
        if self._registry is None:
            raise RuntimeError("Taxonomy version registry has not been initialized")
        return self._registry

    @property
    def is_versioned(self) -> bool:
        return self._versioned_engine is not None

    def resolve_caliber(self, reference_ts: float) -> VersionResolution:
        """Resolve which immutable taxonomy caliber applies at a timestamp."""
        return self.registry.resolve(reference_ts)

    def get_version(self, version_id: str) -> TaxonomyVersion:
        return self.registry.get(version_id)

    def caliber_fingerprint(self, version_id: str) -> str:
        return self.registry.fingerprint(version_id)

    def build_versioned_idf_snapshot(
        self,
        history: Iterable[HistoricalApplicationRecord],
        reference_ts: float,
    ) -> VersionedIdfSnapshot:
        """Materialize per-version IDF tables with temporal event assignment."""
        if self._versioned_engine is None:
            raise RuntimeError("Versioned IDF snapshot requires a multi-version taxonomy config")
        return self._versioned_engine.build_snapshot(history=history, reference_ts=reference_ts)

    def _canonicalize_query_under_version(
        self,
        version: TaxonomyVersion,
        query: SkillAlignmentQuery,
    ) -> SkillAlignmentQuery:
        """Re-express a query's candidate/job skills in the pinned version's tokens."""
        candidate_skills = {
            version.canonicalize(skill): proficiency
            for skill, proficiency in query.candidate_skills.items()
            if str(skill).strip()
        }
        required = tuple(
            dict.fromkeys(
                version.canonicalize(skill)
                for skill in query.required_skills
                if str(skill).strip()
            )
        )
        preferred = tuple(
            dict.fromkeys(
                version.canonicalize(skill)
                for skill in query.preferred_skills
                if str(skill).strip()
                and version.canonicalize(skill) not in required
            )
        )
        return SkillAlignmentQuery(
            candidate_id=query.candidate_id,
            job_id=query.job_id,
            candidate_skills=candidate_skills,
            required_skills=required,
            preferred_skills=preferred,
            reference_ts=query.reference_ts,
        )

    def align_pair_pinned(
        self,
        query: SkillAlignmentQuery,
        version_id: str,
        history: Iterable[HistoricalApplicationRecord] = (),
    ) -> SkillAlignmentScore:
        """Score one pair locked to an explicit, immutable taxonomy version."""
        if self._versioned_engine is None:
            return self.align_pair(query, history=history)
        version = self.registry.get(version_id)
        snapshot = self._versioned_engine.build_snapshot(
            history=history,
            reference_ts=query.reference_ts,
        )
        table = snapshot.table_for(version_id)
        engine = self._versioned_engine.engine_for(version_id)
        pinned_query = self._canonicalize_query_under_version(version, query)
        score = engine.score_query(
            query=pinned_query,
            idf_table=table.idf_table,
            corpus_size=table.corpus_size,
            leaked_filtered=snapshot.leaked_records_filtered,
        )
        return SkillAlignmentScore(
            candidate_id=score.candidate_id,
            job_id=score.job_id,
            alignment_score=score.alignment_score,
            required_coverage=score.required_coverage,
            preferred_coverage=score.preferred_coverage,
            matched_exact=score.matched_exact,
            matched_taxonomy=score.matched_taxonomy,
            missing_required=score.missing_required,
            leaked_records_filtered=score.leaked_records_filtered,
            idf_corpus_size=score.idf_corpus_size,
        )

    def align_batch_versioned(
        self,
        queries: Iterable[SkillAlignmentQuery],
        history: Iterable[HistoricalApplicationRecord] = (),
        pinned_version_id: str | None = None,
    ) -> tuple[dict[str, SkillAlignmentScore], VersionResolution]:
        """Score a batch under one resolved/pinned caliber and report the resolution."""
        if self._versioned_engine is None:
            queries_list = list(queries)
            resolution = self.registry.resolve(
                queries_list[0].reference_ts if queries_list else 0.0
            )
            return self.align_batch(queries_list, history=history), resolution

        queries_list = list(queries)
        reference_ts = queries_list[0].reference_ts if queries_list else 0.0
        if pinned_version_id is not None:
            version = self.registry.get(pinned_version_id)
            resolution = VersionResolution(
                version_id=version.version_id,
                effective_ts=version.effective_ts,
                fingerprint=self.registry.fingerprint(version.version_id),
                is_legacy_fallback=False,
            )
        else:
            resolution = self.registry.resolve(reference_ts)
            version = self.registry.get(resolution.version_id)

        snapshot = self._versioned_engine.build_snapshot(
            history=history,
            reference_ts=reference_ts,
        )
        table = snapshot.table_for(version.version_id)
        engine = self._versioned_engine.engine_for(version.version_id)

        results: dict[str, SkillAlignmentScore] = {}
        for query in queries_list:
            pinned_query = self._canonicalize_query_under_version(version, query)
            results[query.job_id] = engine.score_query(
                query=pinned_query,
                idf_table=table.idf_table,
                corpus_size=table.corpus_size,
                leaked_filtered=snapshot.leaked_records_filtered,
            )
        return results, resolution

    # ------------------------------------------------------------------
    # Legacy API (unchanged behavior)
    # ------------------------------------------------------------------
    def build_idf_snapshot(
        self,
        history: Iterable[HistoricalApplicationRecord],
        reference_ts: float,
    ) -> dict[str, Any]:
        """Compute leakage-free IDF weights and audit counts for a cutoff timestamp."""
        idf_table, corpus_size, filtered = self._engine.compute_leakage_free_idf(
            history=history,
            reference_ts=reference_ts,
        )
        return {
            "reference_ts": reference_ts,
            "corpus_size": corpus_size,
            "leaked_records_filtered": filtered,
            "idf_table": {k: round(v, 6) for k, v in sorted(idf_table.items())},
        }

    def align_pair(
        self,
        query: SkillAlignmentQuery,
        history: Iterable[HistoricalApplicationRecord] = (),
    ) -> SkillAlignmentScore:
        """Score a single candidate-job pair with strict temporal cutoff enforcement."""
        idf_table, corpus_size, filtered = self._engine.compute_leakage_free_idf(
            history=history,
            reference_ts=query.reference_ts,
        )
        return self._engine.score_query(
            query=query,
            idf_table=idf_table,
            corpus_size=corpus_size,
            leaked_filtered=filtered,
        )

    def align_batch(
        self,
        queries: Iterable[SkillAlignmentQuery],
        history: Iterable[HistoricalApplicationRecord] = (),
    ) -> dict[str, SkillAlignmentScore]:
        """Score multiple candidate-job pairs, computing leakage-free IDF per reference_ts."""
        history_list = list(history)
        idf_cache: dict[float, tuple[dict[str, float], int, int]] = {}
        results: dict[str, SkillAlignmentScore] = {}
        for query in queries:
            ts_key = float(query.reference_ts)
            if ts_key not in idf_cache:
                idf_cache[ts_key] = self._engine.compute_leakage_free_idf(
                    history=history_list,
                    reference_ts=ts_key,
                )
            idf_table, corpus_size, filtered = idf_cache[ts_key]
            results[query.job_id] = self._engine.score_query(
                query=query,
                idf_table=idf_table,
                corpus_size=corpus_size,
                leaked_filtered=filtered,
            )
        return results

    def explain_skill_relation(self, candidate_skill: str, job_skill: str) -> dict[str, Any]:
        """Inspect taxonomy relationship between two individual skills."""
        sim, kind = self._engine.pair_similarity(candidate_skill, job_skill)
        return {
            "candidate_skill": normalize_skill_token(candidate_skill),
            "job_skill": normalize_skill_token(job_skill),
            "similarity": round(sim, 6),
            "relation": kind,
        }
