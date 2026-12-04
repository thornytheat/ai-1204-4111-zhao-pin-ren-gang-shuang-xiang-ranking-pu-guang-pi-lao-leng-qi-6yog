"""Versioned skill taxonomy contracts (temporal caliber governance).

A taxonomy *version* is an immutable, content-hashable caliber that becomes
effective at a fixed timestamp.  Historical application events are always
interpreted by the version that was active at their own ``event_ts``, so a
new version can never retroactively rewrite how an old delivery was counted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from job_bilateral_rerank.skill_graph_aligner.contracts import TaxonomyPolicy
from job_bilateral_rerank.skill_graph_aligner.taxonomy_idf_engine import (
    normalize_skill_token,
)


@dataclass(frozen=True)
class TaxonomyVersion:
    """One immutable skill-caliber version with synonym merge and rename rules."""

    version_id: str
    effective_ts: float
    policy: TaxonomyPolicy
    # canonical alias -> merged canonical skill (synonym groups collapse to one token)
    synonym_aliases: dict[str, str] = field(default_factory=dict)
    # old skill token -> renamed token applied *only* at/after this version
    renames: dict[str, str] = field(default_factory=dict)
    description: str = ""

    @classmethod
    def from_dict(
        cls,
        version_id: str,
        raw: dict[str, Any],
        default_effective_ts: float = 0.0,
    ) -> "TaxonomyVersion":
        policy = TaxonomyPolicy.from_dict(raw)
        synonym_groups = raw.get("synonym_groups") or {}
        aliases: dict[str, str] = {}
        for canonical, members in synonym_groups.items():
            canon_norm = normalize_skill_token(str(canonical))
            # The canonical name maps to itself; every member collapses onto it.
            aliases[canon_norm] = canon_norm
            for member in members:
                member_norm = normalize_skill_token(str(member))
                if member_norm in aliases and aliases[member_norm] != canon_norm:
                    raise ValueError(
                        f"Taxonomy version {version_id}: skill '{member_norm}' is mapped to "
                        f"multiple synonym canonical names"
                    )
                aliases[member_norm] = canon_norm

        renames: dict[str, str] = {}
        for old_name, new_name in (raw.get("renames") or {}).items():
            old_norm = normalize_skill_token(str(old_name))
            new_norm = normalize_skill_token(str(new_name))
            if old_norm in renames and renames[old_norm] != new_norm:
                raise ValueError(
                    f"Taxonomy version {version_id}: skill '{old_norm}' has conflicting renames"
                )
            renames[old_norm] = new_norm

        return cls(
            version_id=str(version_id),
            effective_ts=float(raw.get("effective_ts", default_effective_ts)),
            policy=policy,
            synonym_aliases=aliases,
            renames=renames,
            description=str(raw.get("description", "")),
        )

    def canonicalize(self, raw_skill: str) -> str:
        """Interpret a skill token strictly under this version's caliber.

        Order: base normalization -> synonym collapse -> rename.  A skill that
        does not exist in any mapping keeps its base-normalized token, which
        guarantees pre-rename deliveries keep their historical interpretation.
        """
        token = normalize_skill_token(raw_skill)
        if not token:
            return token
        token = self.synonym_aliases.get(token, token)
        token = self.renames.get(token, token)
        return token

    def content_fingerprint(self) -> str:
        """Stable SHA-256 fingerprint of the full caliber content of this version."""
        payload = {
            "version_id": self.version_id,
            "effective_ts": self.effective_ts,
            "nodes": {
                skill_id: {
                    "parent": node.parent_id,
                    "weight": round(node.domain_weight, 10),
                }
                for skill_id, node in sorted(self.policy.nodes.items())
            },
            "parent_match_decay": self.policy.parent_match_decay,
            "sibling_match_decay": self.policy.sibling_match_decay,
            "missing_required_penalty": self.policy.missing_required_penalty,
            "synonym_aliases": dict(sorted(self.synonym_aliases.items())),
            "renames": dict(sorted(self.renames.items())),
        }
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VersionResolution:
    """Result of resolving the active caliber for a point in time."""

    version_id: str
    effective_ts: float
    fingerprint: str
    is_legacy_fallback: bool = False
