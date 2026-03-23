"""Intra-cell mesh routing — Floyd-Warshall all-pairs shortest paths within
a single H3 res-2 cell."""

from __future__ import annotations

from collections import defaultdict

import h3
import numpy as np

from mesh.core.types import GroundStation
from mesh.h3_utils.coverage import _haversine_km


# Maximum ground-link range in km — stations further apart than this are not
# direct neighbours inside the intra-cell mesh.
_MAX_GROUND_LINK_KM = 200.0

_INF = float("inf")


class IntraCellMesh:
    """Per-cell mesh of ground stations with pre-computed all-pairs shortest
    paths (Floyd-Warshall).

    Stations are grouped by their ``cell_res2`` field.  For each cell the
    class builds a complete distance matrix and predecessor matrix so that
    hop-by-hop routes can be recovered in O(path-length) time.
    """

    def __init__(self, stations: list[GroundStation]) -> None:
        # Group stations by their res-2 cell
        self._cells: dict[str, list[GroundStation]] = defaultdict(list)
        for s in stations:
            self._cells[s.cell_res2].append(s)

        # Index: station_id -> GroundStation
        self._station_index: dict[str, GroundStation] = {s.id: s for s in stations}

        # Per-cell routing tables produced by Floyd-Warshall
        #   _dist[cell]  — NxN numpy distance matrix
        #   _next[cell]  — NxN numpy predecessor (next-hop index) matrix
        #   _id_to_idx[cell] — station_id -> matrix index
        #   _idx_to_id[cell] — matrix index -> station_id
        self._dist: dict[str, np.ndarray] = {}
        self._next: dict[str, np.ndarray] = {}
        self._id_to_idx: dict[str, dict[str, int]] = {}
        self._idx_to_id: dict[str, dict[int, str]] = {}

        self._build_all()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_exit_station(self, cell: str, next_cell: str) -> str | None:
        """Return the station ID in *cell* closest to the boundary toward
        *next_cell* (i.e. closest to the centre of *next_cell*)."""
        return self._nearest_station_to_cell(cell, next_cell)

    def find_entry_station(self, cell: str, prev_cell: str) -> str | None:
        """Return the station ID in *cell* closest to the boundary from
        *prev_cell* (i.e. closest to the centre of *prev_cell*)."""
        return self._nearest_station_to_cell(cell, prev_cell)

    def route_within_cell(
        self, src_station_id: str, dst_station_id: str
    ) -> list[str]:
        """Return the hop-by-hop list of station IDs from *src* to *dst*
        inside the same cell.  Returns an empty list if no route exists."""
        src = self._station_index.get(src_station_id)
        dst = self._station_index.get(dst_station_id)
        if src is None or dst is None:
            return []

        cell = src.cell_res2
        if cell != dst.cell_res2:
            return []  # different cells — not an intra-cell route

        id_to_idx = self._id_to_idx.get(cell)
        idx_to_id = self._idx_to_id.get(cell)
        nxt = self._next.get(cell)
        if id_to_idx is None or nxt is None or idx_to_id is None:
            return []

        si = id_to_idx.get(src_station_id)
        di = id_to_idx.get(dst_station_id)
        if si is None or di is None:
            return []

        # Reconstruct path from next-hop matrix
        path: list[str] = [src_station_id]
        cur = si
        visited: set[int] = {cur}
        while cur != di:
            cur = int(nxt[cur, di])
            if cur < 0 or cur in visited:
                return []  # unreachable
            visited.add(cur)
            path.append(idx_to_id[cur])
        return path

    def recompute(self, stations: list[GroundStation] | None = None) -> None:
        """Rebuild all routing tables.  Optionally accepts a fresh station
        list (e.g. when a station goes offline/online)."""
        if stations is not None:
            self._cells.clear()
            self._station_index.clear()
            for s in stations:
                self._cells[s.cell_res2].append(s)
                self._station_index[s.id] = s
        self._build_all()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_all(self) -> None:
        """Run Floyd-Warshall for every cell."""
        self._dist.clear()
        self._next.clear()
        self._id_to_idx.clear()
        self._idx_to_id.clear()

        for cell, sts in self._cells.items():
            if len(sts) < 2:
                # Single-station cell — trivial routing
                if sts:
                    self._id_to_idx[cell] = {sts[0].id: 0}
                    self._idx_to_id[cell] = {0: sts[0].id}
                    self._dist[cell] = np.zeros((1, 1))
                    self._next[cell] = np.full((1, 1), -1, dtype=int)
                continue

            n = len(sts)
            id_to_idx = {s.id: i for i, s in enumerate(sts)}
            idx_to_id = {i: s.id for i, s in enumerate(sts)}

            dist = np.full((n, n), _INF)
            nxt = np.full((n, n), -1, dtype=int)

            # Fill initial edges (direct links between nearby stations)
            for i in range(n):
                dist[i, i] = 0.0
                nxt[i, i] = i
                for j in range(i + 1, n):
                    d = _haversine_km(sts[i].lat, sts[i].lng, sts[j].lat, sts[j].lng)
                    if d <= _MAX_GROUND_LINK_KM:
                        dist[i, j] = d
                        dist[j, i] = d
                        nxt[i, j] = j
                        nxt[j, i] = i

            # Floyd-Warshall
            for k in range(n):
                for i in range(n):
                    if dist[i, k] == _INF:
                        continue
                    for j in range(n):
                        candidate = dist[i, k] + dist[k, j]
                        if candidate < dist[i, j]:
                            dist[i, j] = candidate
                            nxt[i, j] = nxt[i, k]

            self._dist[cell] = dist
            self._next[cell] = nxt
            self._id_to_idx[cell] = id_to_idx
            self._idx_to_id[cell] = idx_to_id

    def _nearest_station_to_cell(self, cell: str, other_cell: str) -> str | None:
        """Return the station in *cell* geographically closest to the centre
        of *other_cell*."""
        sts = self._cells.get(cell)
        if not sts:
            return None

        target_lat, target_lng = h3.cell_to_latlng(other_cell)
        best_id: str | None = None
        best_dist = _INF

        for s in sts:
            d = _haversine_km(s.lat, s.lng, target_lat, target_lng)
            if d < best_dist:
                best_dist = d
                best_id = s.id

        return best_id
