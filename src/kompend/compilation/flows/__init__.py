"""Two-phase compilation flow modules.

- :mod:`assembly` — wiki assembly, edge building, concept merging (pure)
- :mod:`extraction` — LLM extraction from source documents
- :mod:`generation` — per-concept page generation and wiki assembly
- :mod:`references` — bibliographic reference detection and extraction
"""

from kompend.compilation.flows.assembly import (
    ConceptMergeDiagnostics,
    ConceptMergeSettings,
    attach_attributes_to_nodes,
    attach_tags_to_nodes,
    build_edges,
    build_tree_texts,
    diagnose_concept_merge,
    diagnose_concepts_for_budget,
    merge_concepts_for_budget,
    merge_similar_concepts,
)

__all__ = [
    "ConceptMergeDiagnostics",
    "ConceptMergeSettings",
    "attach_attributes_to_nodes",
    "attach_tags_to_nodes",
    "build_edges",
    "build_tree_texts",
    "diagnose_concept_merge",
    "diagnose_concepts_for_budget",
    "merge_concepts_for_budget",
    "merge_similar_concepts",
]
