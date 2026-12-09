"""Persistent storage for extracted bibliographic references.

Backed by the ``bib_references`` table of the single ``.kompend/kompend.db`` store,
keyed by ``(source, ref_id)``; each row carries the full CSL JSON dict in a
``payload`` column so no field is lost.

The store is loaded once at pipeline start and saved after all sources
are processed. A re-run merges new references with existing ones so the
store is cumulative across compilations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import delete, literal_column, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from kompend.core.models.references import Reference
from kompend.core.store import core_connection, open_store, vault_db_path
from kompend.core.store.tables import bib_references
from kompend.core.text.matching import cosine
from kompend.core.types import ReasonCode
from kompend.core.utils.union_find import connected_components
from kompend.logging import get_logger
from kompend.rag.embedding_pydantic import make_provider

__all__ = ["ReferenceStore", "consolidate_references", "merge_similar_references"]

#: Cosine similarity threshold for fuzzy reference dedup.
_REF_MERGE_THRESHOLD = 0.85

logger = get_logger(__name__)


class ReferenceStore:
    """JSON-backed store of bibliographic references per source.

    File shape::

        {
          "sources/example_paper.pdf": [
            {"id": "smith2020", "type": "article-journal", ...},
            ...
          ],
          "sources/report.md": [ ... ]
        }

    Parameters
    ----------
    references_file:
        File to read/write. Created lazily on first save.
    """

    def __init__(self, references_file: Path, base_dir: Path | None = None) -> None:
        self._file = references_file
        self._db_path = vault_db_path(base_dir if base_dir is not None else references_file)
        self._data: dict[str, list[dict[str, Any]]] = {}
        self.load()

    def load(self) -> None:
        """Read the references into memory, grouped by source in stored order."""
        if not self._db_path.exists():
            self._data = {}
            return
        with open_store(self._db_path) as conn, core_connection(conn) as core:
            # ``rowid`` is the implicit insertion order: the table has a composite
            # primary key and therefore no declared ordering column, and the
            # in-memory records must load back in the order they were saved.
            rows = core.execute(select(bib_references).order_by(literal_column("rowid"))).mappings().all()
        data: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            try:
                ref = json.loads(row["payload"])
            except json.JSONDecodeError:
                logger.warning(
                    "ReferenceStore: corrupt payload for %s — skipping",
                    row["source"],
                    extra={"reason_code": ReasonCode.CORRUPT_CACHE},
                )
                continue
            data.setdefault(row["source"], []).append(ref)
        self._data = data

    def save(self) -> None:
        """Persist the in-memory store (full overwrite).

        ``ref_id`` is the reference's CSL ``id`` when present (made unique
        within the source), else its list position; the full dict is preserved
        in the ``payload`` column, so load round-trips exactly.
        """
        rows: list[dict[str, str]] = []
        for source, refs in self._data.items():
            seen: set[str] = set()
            for index, ref in enumerate(refs):
                base = str(ref.get("id") or f"#{index}")
                ref_id = base
                suffix = 1
                while ref_id in seen:
                    ref_id = f"{base}#{suffix}"
                    suffix += 1
                seen.add(ref_id)
                rows.append({"source": source, "ref_id": ref_id, "payload": json.dumps(ref)})
        with open_store(self._db_path) as conn, core_connection(conn) as core:
            core.execute(delete(bib_references))
            if rows:
                core.execute(sqlite_insert(bib_references), rows)

    def add_source(self, source: str, refs: list[Reference]) -> int:
        """Replace the reference list for *source* with *refs*.

        Returns the number of references stored.
        """
        self._data[source] = [r.model_dump() for r in refs]
        return len(self._data[source])

    def get_source(self, source: str) -> list[Reference]:
        """Return all references for a given source."""
        raw_list = self._data.get(source, [])
        out: list[Reference] = []
        for raw in raw_list:
            try:
                out.append(Reference.model_validate(raw))
            except Exception as exc:  # one malformed entry is skipped, never the whole source's references
                logger.debug("ReferenceStore: skipping malformed entry in %s: %s", source, exc)
        return out

    def record_in_text_keys(self, keys_by_id: dict[str, set[str]]) -> int:
        """Merge in-text citation markers into the references they cite.

        *keys_by_id* maps a reference id to the markers a page used for it.
        A reference present in several sources is updated wherever it
        appears. Nothing is saved here: the caller saves once after the
        whole output pass, so a page loop does not rewrite the database per
        page.

        Returns the number of references whose ``in_text_keys`` changed.
        """
        if not keys_by_id:
            return 0
        updated = 0
        for refs in self._data.values():
            for raw in refs:
                ref_id = raw.get("id")
                markers = keys_by_id.get(ref_id) if isinstance(ref_id, str) else None
                if not markers:
                    continue
                existing = raw.get("in_text_keys")
                current = [key for key in existing if isinstance(key, str)] if isinstance(existing, list) else []
                merged = list(dict.fromkeys([*current, *sorted(markers)]))
                if merged == current and isinstance(existing, list):
                    continue
                raw["in_text_keys"] = merged
                updated += 1
        return updated

    def unresolved_indices(self, source: str | None = None) -> list[tuple[str, int]]:
        """Return ``(source, index)`` pairs for stored refs lacking DOI and URL.

        Parameters
        ----------
        source:
            When given, only that source is scanned. Otherwise every source
            in the store is scanned.
        """
        sources = [source] if source else list(self._data)
        pairs: list[tuple[str, int]] = []
        for src in sources:
            for i, raw in enumerate(self._data.get(src, [])):
                if not raw.get("doi") and not raw.get("url"):
                    pairs.append((src, i))
        return pairs

    def update_reference(
        self,
        source: str,
        index: int,
        *,
        doi: str = "",
        url: str = "",
    ) -> bool:
        """Set the DOI/URL of a stored reference.

        Returns ``True`` if a non-empty value was written to a previously
        empty field. Never overwrites an existing identifier.
        """
        ref_list = self._data.get(source)
        if not ref_list or index < 0 or index >= len(ref_list):
            return False
        raw = ref_list[index]
        changed = False
        doi_norm = doi.strip()
        if doi_norm and not raw.get("doi"):
            raw["doi"] = doi_norm
            changed = True
        url_norm = url.strip()
        if url_norm and not raw.get("url"):
            raw["url"] = url_norm
            changed = True
        return changed

    def all_references(self) -> list[Reference]:
        """Return all references across all sources (deduped by label).

        When the same reference appears in multiple sources, the first
        occurrence is kept and its ``citing_source`` is updated to include
        all sources that cite it.
        """
        seen: dict[str, Reference] = {}
        for source in sorted(self._data):
            for ref in self.get_source(source):
                label = ref.short_label()
                if label:
                    if label in seen:
                        # Merge citing sources from duplicate
                        existing = seen[label]
                        existing_sources = [s.strip() for s in existing.citing_source.split(";") if s.strip()]
                        new_sources = [s.strip() for s in ref.citing_source.split(";") if s.strip()]
                        merged = list(dict.fromkeys(existing_sources + new_sources))
                        existing.citing_source = "; ".join(merged)
                    else:
                        seen[label] = ref
        return list(seen.values())

    def total_count(self) -> int:
        """Total number of references across all sources."""
        return sum(len(v) for v in self._data.values())

    def source_count(self) -> int:
        """Number of sources with at least one reference."""
        return len([k for k, v in self._data.items() if v])

    def to_dict(self) -> dict[str, list[dict[str, Any]]]:
        """Return a plain-dict copy of the store (for serialization/tests)."""
        return self._data.copy()

    def deduplicate(self, embedding_model: str = "", *, threshold: float = _REF_MERGE_THRESHOLD) -> int:
        """In-place fuzzy dedup of references across all sources.

        Uses embedding cosine similarity (same pattern as
        :func:`kompend.compilation.flows.assembly.merge_similar_concepts`)
        to find near-duplicate references whose titles are slightly
        different (e.g. capitalisation, abbreviation, minor typos).

        When *embedding_model* is empty or ``"hash"``, no fuzzy merge
        occurs — only exact-key dedup (DOI, label) runs.

        Returns the number of references removed.
        """
        all_refs = self.all_references()
        before = len(all_refs)
        if before <= 1:
            return 0

        merged = merge_similar_references(
            all_refs,
            embedding_model,
            threshold=threshold,
        )
        removed = before - len(merged)
        if removed == 0:
            return 0

        # Rewrite store: group merged references by their citing_source.
        # A reference cited by multiple sources keeps all source keys.
        self._data = {}
        for ref in merged:
            source = ref.citing_source or "unknown"
            self._data.setdefault(source, []).append(ref.model_dump())

        logger.info(
            "ReferenceStore: fuzzy dedup removed %d near-duplicate(s) (%d → %d, threshold=%.2f)",
            removed,
            before,
            len(merged),
            threshold,
        )
        return removed


def consolidate_references(
    references: list[Reference],
    embedding_model: str = "",
    *,
    threshold: float = _REF_MERGE_THRESHOLD,
) -> list[Reference]:
    """Deduplicate and consolidate references into a flat list.

    This is the public entry point for producing a global OKF
    ``references.json`` from per-source reference stores. It runs
    exact-key dedup first, then optional fuzzy merge.
    """
    return merge_similar_references(references, embedding_model, threshold=threshold)


def merge_similar_references(
    references: list[Reference],
    embedding_model: str,
    *,
    threshold: float = _REF_MERGE_THRESHOLD,
) -> list[Reference]:
    """Merge references whose embeddings are above *threshold*.

    Uses the configured embedding provider (same pattern as
    :func:`kompend.compilation.flows.assembly.merge_similar_concepts`).
    Groups references greedily via Union-Find: for every pair with
    cosine similarity >= threshold, metadata is merged (sources unioned,
    in-text keys unioned, longest title kept as canonical).

    Exact-key dedup (same DOI or same short_label) always runs first,
    even when embeddings are unavailable.

    When the embedding provider fails (e.g. model not found), references
    are returned with only exact-key dedup applied.
    """
    if not references:
        return []

    deduped = _exact_dedup_references(references)
    return _fuzzy_dedup_references(deduped, embedding_model, threshold)


def _exact_dedup_references(references: list[Reference]) -> list[Reference]:
    """Deduplicate references by DOI or short-label match.

    Returns merged references where duplicates are combined via
    :func:`_merge_ref_group`.
    """
    exact_groups: list[list[Reference]] = []
    seen_doi: dict[str, int] = {}
    seen_label: dict[str, int] = {}

    for ref in references:
        matched_idx: int | None = None

        doi = ref.doi.strip().lower()
        if doi and doi in seen_doi:
            matched_idx = seen_doi[doi]

        if matched_idx is None:
            label = ref.short_label()
            if label and label in seen_label:
                matched_idx = seen_label[label]

        if matched_idx is not None:
            exact_groups[matched_idx].append(ref)
        else:
            exact_groups.append([ref])
            idx = len(exact_groups) - 1
            if doi:
                seen_doi[doi] = idx
            label = ref.short_label()
            if label:
                seen_label[label] = idx

    return [_merge_ref_group(g) for g in exact_groups]


def _fuzzy_dedup_references(
    references: list[Reference],
    embedding_model: str,
    threshold: float,
) -> list[Reference]:
    """Embedding-based fuzzy dedup using cosine similarity.

    Uses Union-Find to group references whose embeddings are above
    *threshold*, then merges each group via :func:`_merge_ref_group`.

    When the embedding provider or embedding call fails, references are
    returned unchanged (exact dedup only).
    """
    if len(references) <= 1:
        return references
    if not embedding_model or embedding_model == "hash":
        return references

    try:
        provider = make_provider(embedding_model)
    except Exception as exc:  # fuzzy merge is an optional tier: without a provider, exact dedup stands
        logger.debug("Reference fuzzy merge disabled: provider creation failed: %s", exc)
        return references

    texts = [_ref_embedding_text(r) for r in references]
    try:
        vecs = [provider.embed(t) for t in texts]
    except Exception as exc:  # a failed embedding call drops this optional tier, never the references
        logger.debug("Reference fuzzy merge disabled: embedding call failed: %s", exc)
        return references

    n = len(references)
    similar: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if cosine(vecs[i], vecs[j]) >= threshold:
                similar.append((i, j))

    groups = connected_components(n, similar)
    result = [_merge_ref_group([references[m] for m in members]) for members in groups.values()]

    merged_count = n - len(result)
    if merged_count:
        logger.info(
            "Reference fuzzy merge: %d near-duplicate group(s) combined (%d → %d, threshold=%.2f)",
            merged_count,
            n,
            len(result),
            threshold,
        )
    return result


# ── Standalone functions ────────────────────────────────────────────────


def _ref_embedding_text(ref: Reference) -> str:
    """Build the text used to embed a reference for fuzzy matching."""
    parts: list[str] = []
    if ref.title:
        parts.append(ref.title)
    first_author = ""
    if ref.author:
        a0 = ref.author[0]
        first_author = a0.literal or a0.family or ""
    if first_author:
        parts.append(first_author)
    if ref.container_title:
        parts.append(ref.container_title)
    if ref.issued:
        parts.append(ref.issued)
    return " ".join(parts).strip().lower()


def _merge_ref_group(group: list[Reference]) -> Reference:
    """Merge a list of references into a single canonical reference.

    Keeps the reference with the most populated fields as the base,
    then unions ``citing_source`` and ``in_text_keys`` from all members.
    """
    if len(group) == 1:
        return group[0]

    # Pick the reference with the most non-empty CSL fields as base.
    def _richness(r: Reference) -> int:
        return sum(1 for v in (r.title, r.doi, r.author, r.container_title, r.volume, r.pages, r.publisher, r.url) if v)

    base = max(group, key=_richness)

    all_sources: list[str] = []
    all_keys: list[str] = []
    seen_sources: set[str] = set()
    seen_keys: set[str] = set()

    for ref in group:
        src = ref.citing_source
        if src and src not in seen_sources:
            all_sources.append(src)
            seen_sources.add(src)
        for k in ref.in_text_keys:
            if k not in seen_keys:
                all_keys.append(k)
                seen_keys.add(k)

    return base.model_copy(
        update={
            "citing_source": "; ".join(all_sources) if len(all_sources) > 1 else (all_sources[0] if all_sources else base.citing_source),
            "in_text_keys": all_keys,
        }
    )
