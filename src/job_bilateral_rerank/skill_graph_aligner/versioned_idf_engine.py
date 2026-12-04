"""Version-aware, leakage-free IDF estimator.

Historical application events are partitioned by the caliber that was active
at each event's own timestamp.  Every event is canonicalized strictly under
its contemporaneous version: synonym merges and renames introduced by a later
version never rewrite an earlier delivery.  IDF tables are therefore produced
per version, and a scorer always reads the table belonging to its pinned caliber.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from job_bilateral_rerank.skill_graph_aligner.contracts import (
    HistoricalApplicationRecord,
)
from job_bilateral_rerank.skill_graph_aligner.taxonomy_idf_engine import (
    TaxonomyIdfEngine,
    normalize_skill_token,
)
from job_bilateral_rerank.skill_graph_aligner.version_registry import (
    TaxonomyVersionRegistry,
)
from job_bilateral_rerank.skill_graph_aligner.versioned_taxonomy import (
    TaxonomyVersion,
)


@dataclass(frozen=True)
class VersionedIdfTable:
    """IDF weights computed for one pinned taxonomy version."""

    version_id: str
    fingerprint: str
    idf_table: dict[str, float]
    corpus_size: int
    # diagnostics supporting reconciliation of historical interpretation
    events_assigned: int
    synonym_collapsed_occurrences: int
    rename_applied_occurrences: int

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "fingerprint": self.fingerprint,
            "corpus_size": self.corpus_size,
            "events_assigned": self.events_assigned,
            "synonym_collapsed_occurrences": self.synonym_collapsed_occurrences,
            "rename_applied_occurrences": self.rename_applied_occurrences,
            "idf_table": {k: round(v, 6) for k, v in sorted(self.idf_table.items())},
        }


@dataclass(frozen=True)
class VersionedIdfSnapshot:
    """All per-version IDF tables derived from one history cut."""

    reference_ts: float
    leaked_records_filtered: int
    tables: tuple[VersionedIdfTable, ...]

    def table_for(self, version_id: str) -> VersionedIdfTable:
        for table in self.tables:
            if table.version_id == version_id:
                return table
        raise KeyError(f"No IDF table materialized for taxonomy version {version_id}")

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_ts": self.reference_ts,
            "leaked_records_filtered": self.leaked_records_filtered,
            "tables": [table.to_dict() for table in self.tables],
        }


class VersionedTaxonomyIdfEngine:
    """Temporal IDF estimator and per-version taxonomy alignment engines."""

    def __init__(self, registry: TaxonomyVersionRegistry) -> None:
        self.registry = registry
        self._engines: dict[str, TaxonomyIdfEngine] = {
            version.version_id: TaxonomyIdfEngine(version.policy)
            for version in registry.versions
        }

    def engine_for(self, version_id: str) -> TaxonomyIdfEngine:
        return self._engines[version_id]

    def _canonicalize_event(
        self,
        version: TaxonomyVersion,
        raw_skills: Iterable[str],
    ) -> tuple[set[str], int, int]:
        """Deduplicate one event's skills under one version, counting merges/renames.

        Two synonym skills observed inside the same historical delivery collapse
        onto a single canonical token and therefore contribute only one document
        frequency entry (counted once, never twice).
        """
        collapsed = 0
        renamed = 0
        canonical_skills: set[str] = set()
        for raw in raw_skills:
            token = str(raw).strip()
            if not token:
                continue
            normalized = normalize_skill_token(token)
            after_synonym = version.synonym_aliases.get(normalized, normalized)
            if after_synonym != normalized:
                collapsed += 1
            final_token = version.renames.get(after_synonym, after_synonym)
            if final_token != after_synonym:
                renamed += 1
            canonical_skills.add(final_token)
        return canonical_skills, collapsed, renamed

    def build_snapshot(
        self,
        history: Iterable[HistoricalApplicationRecord],
        reference_ts: float,
    ) -> VersionedIdfSnapshot:
        """Partition history by contemporaneous version and build per-version IDF.

        Strict temporal cutoff: records with ``event_ts >= reference_ts`` are
        filtered before any statistical aggregation (TRAP-42 preserved).
        """
        # version_id -> per-skill document frequency and assigned event count
        doc_freq: dict[str, dict[str, int]] = {
            version.version_id: {} for version in self.registry.versions
        }
        corpus_sizes: dict[str, int] = {
            version.version_id: 0 for version in self.registry.versions
        }
        synonym_counts: dict[str, int] = {
            version.version_id: 0 for version in self.registry.versions
        }
        rename_counts: dict[str, int] = {
            version.version_id: 0 for version in self.registry.versions
        }
        leaked = 0

        for record in history:
            if record.event_ts >= reference_ts:
                leaked += 1
                continue
            version = self.registry.resolve_version(record.event_ts)
            canonical_skills, collapsed, renamed = self._canonicalize_event(
                version,
                record.skills_observed,
            )
            corpus_sizes[version.version_id] += 1
            synonym_counts[version.version_id] += collapsed
            rename_counts[version.version_id] += renamed
            freq_map = doc_freq[version.version_id]
            for skill in canonical_skills:
                freq_map[skill] = freq_map.get(skill, 0) + 1

        tables: list[VersionedIdfTable] = []
        for version in self.registry.versions:
            corpus_size = corpus_sizes[version.version_id]
            freq_map = doc_freq[version.version_id]
            idf_table: dict[str, float] = {}
            for skill, df in freq_map.items():
                idf_table[skill] = math.log((corpus_size + 1.0) / (df + 1.0)) + 1.0
            tables.append(
                VersionedIdfTable(
                    version_id=version.version_id,
                    fingerprint=self.registry.fingerprint(version.version_id),
                    idf_table=idf_table,
                    corpus_size=corpus_size,
                    events_assigned=corpus_size,
                    synonym_collapsed_occurrences=synonym_counts[version.version_id],
                    rename_applied_occurrences=rename_counts[version.version_id],
                )
            )

        return VersionedIdfSnapshot(
            reference_ts=reference_ts,
            leaked_records_filtered=leaked,
            tables=tuple(tables),
        )
