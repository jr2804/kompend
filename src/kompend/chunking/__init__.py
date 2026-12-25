"""kompend chunking tier."""

from __future__ import annotations

import lazy_loader as lazy

__getattr__, __dir__, __all__ = lazy.attach(
    __name__,
    submod_attrs={
        "extractors": ["extract_structured"],
        "hierarchical": ["HierarchicalChunker"],
    },
)
