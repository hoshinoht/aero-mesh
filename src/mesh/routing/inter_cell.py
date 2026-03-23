"""Inter-cell routing — Yen's K shortest paths with TTL cache."""

from __future__ import annotations

import time
from dataclasses import dataclass

import networkx as nx

from mesh.core.config import K_ROUTES, ROUTE_CACHE_TTL


def find_k_routes(
    graph: nx.Graph,
    src_cell: str,
    dst_cell: str,
    k: int = K_ROUTES,
) -> list[list[str]]:
    """Return up to *k* shortest simple paths (by edge weight) between two
    H3 res-2 cells using Yen's algorithm.

    Each path is a list of H3 cell ID strings.  Returns an empty list when no
    path exists.
    """
    if src_cell not in graph or dst_cell not in graph:
        return []

    try:
        gen = nx.shortest_simple_paths(graph, src_cell, dst_cell, weight="weight")
        routes: list[list[str]] = []
        for path in gen:
            routes.append(path)
            if len(routes) >= k:
                break
        return routes
    except nx.NetworkXNoPath:
        return []


# ---------------------------------------------------------------------------
# TTL route cache
# ---------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    routes: list[list[str]]
    timestamp: float


class RouteCache:
    """TTL-based cache for inter-cell route lookups.

    Keys are ``(src_cell, dst_cell)`` tuples.
    """

    def __init__(self, ttl: float = ROUTE_CACHE_TTL) -> None:
        self._ttl = ttl
        self._store: dict[tuple[str, str], _CacheEntry] = {}

    # -- public API ---------------------------------------------------------

    def get(self, src: str, dst: str) -> list[list[str]] | None:
        """Return cached routes or ``None`` if absent / expired."""
        entry = self._store.get((src, dst))
        if entry is None:
            return None
        if time.time() - entry.timestamp > self._ttl:
            del self._store[(src, dst)]
            return None
        return entry.routes

    def put(self, src: str, dst: str, routes: list[list[str]]) -> None:
        """Store *routes* with the current timestamp."""
        self._store[(src, dst)] = _CacheEntry(routes=routes, timestamp=time.time())

    def invalidate(self, cell_id: str) -> None:
        """Remove every cached route that passes through *cell_id*."""
        keys_to_remove = [
            key
            for key, entry in self._store.items()
            if any(cell_id in path for path in entry.routes)
        ]
        for key in keys_to_remove:
            del self._store[key]

    def clear(self) -> None:
        """Drop all cached entries."""
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)
