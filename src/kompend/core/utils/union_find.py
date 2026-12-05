"""Small union-find (disjoint set) helper.

Used by merge/dedup passes that cluster items by pairwise equivalence.
"""

from __future__ import annotations

from collections.abc import Iterable


def connected_components(n: int, pairs: Iterable[tuple[int, int]]) -> dict[int, list[int]]:
    """Group ``n`` items by undirected equivalence pairs.

    Args:
        n: Number of items (indices ``0..n-1``).
        pairs: Index pairs to union.

    Returns:
        Mapping of representative index to member indices.
    """
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx < ry:
            parent[ry] = rx
        else:
            parent[rx] = ry

    for i, j in pairs:
        _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)
    return groups
