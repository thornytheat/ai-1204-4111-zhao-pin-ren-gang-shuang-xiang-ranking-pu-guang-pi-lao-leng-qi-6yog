"""Temporal taxonomy version registry.

Owns the full ordered set of immutable :class:`TaxonomyVersion` calibers and
resolves which version applies at any timestamp.  Resolution is strictly
temporal: the newest version whose ``effective_ts`` is not later than the
reference timestamp wins.  Events before the first explicit version fall back
to the legacy single-policy caliber, preserving the historical interpretation.
"""

from __future__ import annotations

from typing import Any, Iterable

from job_bilateral_rerank.core.bilateral_db import PolicyConfigError
from job_bilateral_rerank.skill_graph_aligner.contracts import TaxonomyPolicy
from job_bilateral_rerank.skill_graph_aligner.versioned_taxonomy import (
    TaxonomyVersion,
    VersionResolution,
)


class TaxonomyVersionRegistry:
    """Immutable, content-fingerprinted registry of ordered taxonomy calibers."""

    def __init__(
        self,
        versions: Iterable[TaxonomyVersion],
        legacy_policy: TaxonomyPolicy | None = None,
    ) -> None:
        ordered = sorted(versions, key=lambda v: (v.effective_ts, v.version_id))
        ids = [v.version_id for v in ordered]
        if len(set(ids)) != len(ids):
            raise PolicyConfigError("Duplicate taxonomy version_id detected in registry")
        if len({v.effective_ts for v in ordered}) != len(ordered):
            raise PolicyConfigError("Taxonomy versions must have distinct effective_ts values")
        self._versions: tuple[TaxonomyVersion, ...] = tuple(ordered)
        self._by_id: dict[str, TaxonomyVersion] = {v.version_id: v for v in ordered}
        self._legacy_policy = legacy_policy or (ordered[0].policy if ordered else None)
        self._fingerprints = {v.version_id: v.content_fingerprint() for v in ordered}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TaxonomyVersionRegistry":
        """Build a registry from policy config.

        Supported shapes:
        * ``config["taxonomy_versions"]``: ordered list of full version blocks
          (each block carries its own ``effective_ts`` and taxonomy content).
        * legacy single ``config["taxonomy"]``: treated as one implicit version.
        """
        raw_versions = config.get("taxonomy_versions")
        if isinstance(raw_versions, list) and raw_versions:
            versions: list[TaxonomyVersion] = []
            for index, block in enumerate(raw_versions):
                version_id = str(block.get("version_id") or f"taxonomy_v{index + 1}")
                effective_ts = float(block.get("effective_ts"))
                versions.append(
                    TaxonomyVersion.from_dict(
                        version_id=version_id,
                        raw=block,
                        default_effective_ts=effective_ts,
                    )
                )
            legacy_policy = versions[0].policy
            return cls(versions=versions, legacy_policy=legacy_policy)

        taxonomy_cfg = config.get("taxonomy", config)
        legacy_policy = TaxonomyPolicy.from_dict(taxonomy_cfg)
        implicit = TaxonomyVersion(
            version_id=str(config.get("policy_version", "legacy")),
            effective_ts=0.0,
            policy=legacy_policy,
            description="implicit single-version legacy caliber",
        )
        return cls(versions=(implicit,), legacy_policy=legacy_policy)

    @property
    def versions(self) -> tuple[TaxonomyVersion, ...]:
        return self._versions

    @property
    def current_version_id(self) -> str:
        if not self._versions:
            raise PolicyConfigError("Taxonomy registry contains no versions")
        return self._versions[-1].version_id

    def get(self, version_id: str) -> TaxonomyVersion:
        if version_id not in self._by_id:
            raise PolicyConfigError(f"Unknown taxonomy version_id: {version_id}")
        return self._by_id[version_id]

    def fingerprint(self, version_id: str) -> str:
        self.get(version_id)
        return self._fingerprints[version_id]

    def resolve_version(self, reference_ts: float) -> TaxonomyVersion:
        """Return the newest caliber effective at ``reference_ts`` (temporal cutoff)."""
        chosen: TaxonomyVersion | None = None
        for version in self._versions:
            if version.effective_ts <= reference_ts:
                chosen = version
            else:
                break
        if chosen is None:
            # No explicit caliber existed yet: fall back to the earliest frozen version
            # so pre-upgrade history is still interpreted under a stable, known policy.
            chosen = self._versions[0]
        return chosen

    def resolve(self, reference_ts: float) -> VersionResolution:
        version = self.resolve_version(reference_ts)
        is_legacy = bool(self._versions and reference_ts < self._versions[0].effective_ts)
        return VersionResolution(
            version_id=version.version_id,
            effective_ts=version.effective_ts,
            fingerprint=self._fingerprints[version.version_id],
            is_legacy_fallback=is_legacy,
        )

    def versions_for_event_window(
        self,
        event_timestamps: Iterable[float],
    ) -> dict[float, str]:
        """Map each distinct event timestamp to the version active at that moment."""
        return {ts: self.resolve_version(ts).version_id for ts in set(event_timestamps)}
