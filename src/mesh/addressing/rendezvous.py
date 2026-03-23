"""Rendezvous hashing for deterministic home cell assignment.

Every ICAO address maps to K home cells on the globe. Any node can
independently compute the same K cells — no coordination needed.

Uses two-tier weighted rendezvous hashing:
  score(ICAO, cell) = hash_weight(ICAO, cell) * coverage_bonus(cell)

Cells with ground stations get a coverage multiplier, so home cells
strongly prefer cells with infrastructure while preserving the full
H3 space for future expansion. When new stations deploy, only the
affected cells' weights change — minimal disruption.
"""

from __future__ import annotations

import hashlib
import math
import struct
import threading
from functools import lru_cache

import h3

from mesh.core.config import H3_RES_INTER, K_HOME_CELLS


# ---------------------------------------------------------------------------
# Coverage registry — tracks which cells have ground infrastructure
# ---------------------------------------------------------------------------

# Default coverage bonus for cells with ground stations
COVERAGE_MULTIPLIER = 10.0
# Minimum bonus for uncovered cells (keeps them as candidates)
UNCOVERED_MULTIPLIER = 1.0


class CoverageRegistry:
    """Global registry of cells that have ground station coverage.

    Any node can populate this from known station positions. The registry
    is shared across the process and affects home cell selection weights.

    Thread-safe for concurrent updates.
    """

    def __init__(self) -> None:
        self._covered_cells: set[str] = set()
        self._lock = threading.Lock()

    def register_station(self, cell_res2: str) -> None:
        """Mark a cell as having ground station coverage."""
        with self._lock:
            self._covered_cells.add(cell_res2)

    def register_stations_bulk(self, cells: set[str] | list[str]) -> None:
        """Mark multiple cells as covered."""
        with self._lock:
            self._covered_cells.update(cells)

    def unregister_station(self, cell_res2: str) -> None:
        """Remove coverage from a cell (e.g., station failure)."""
        with self._lock:
            self._covered_cells.discard(cell_res2)

    def is_covered(self, cell_id: str) -> bool:
        with self._lock:
            return cell_id in self._covered_cells

    def coverage_bonus(self, cell_id: str) -> float:
        """Return the coverage multiplier for a cell.

        Covered cells get COVERAGE_MULTIPLIER (default 10x).
        Uncovered cells get UNCOVERED_MULTIPLIER (default 1x).
        """
        with self._lock:
            if cell_id in self._covered_cells:
                return COVERAGE_MULTIPLIER
            return UNCOVERED_MULTIPLIER

    @property
    def covered_count(self) -> int:
        with self._lock:
            return len(self._covered_cells)

    @property
    def covered_cells(self) -> set[str]:
        with self._lock:
            return set(self._covered_cells)

    def clear(self) -> None:
        with self._lock:
            self._covered_cells.clear()


# Global registry instance — populated at startup from known stations
_registry = CoverageRegistry()


def get_registry() -> CoverageRegistry:
    """Get the global coverage registry."""
    return _registry


def init_registry_from_stations(stations) -> None:
    """Initialize the coverage registry from a list of GroundStation objects.

    Call this at startup or when the station network changes.
    """
    _registry.clear()
    cells = {s.cell_res2 for s in stations}
    _registry.register_stations_bulk(cells)


# ---------------------------------------------------------------------------
# Cell enumeration
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _all_res2_cells() -> tuple[str, ...]:
    """Get all H3 resolution-2 cells (cached, computed once)."""
    res0 = h3.get_res0_cells()
    cells = set()
    for c in res0:
        cells.update(h3.cell_to_children(c, H3_RES_INTER))
    return tuple(sorted(cells))


# ---------------------------------------------------------------------------
# Core hashing
# ---------------------------------------------------------------------------

def _rendezvous_weight(icao: str, cell_id: str) -> float:
    """Compute base rendezvous hash weight for (ICAO, cell) pair.

    Uses SHA-256 for uniform distribution. Returns a 64-bit integer
    used as the base score before coverage weighting.
    """
    digest = hashlib.sha256(f"{icao}:{cell_id}".encode()).digest()
    return struct.unpack(">Q", digest[:8])[0]


def _weighted_score(icao: str, cell_id: str) -> float:
    """Compute coverage-weighted rendezvous score.

    score = hash_weight * coverage_bonus

    Covered cells get 10x the score, so they're strongly preferred.
    Uncovered cells remain candidates with 1x weight as fallback.
    """
    base = _rendezvous_weight(icao, cell_id)
    bonus = _registry.coverage_bonus(cell_id)
    return base * bonus


def home_cells(icao: str, k: int = K_HOME_CELLS) -> list[str]:
    """Compute the K home cells for an ICAO address.

    Uses two-tier weighted rendezvous hashing:
    - Cells with ground stations are 10x more likely to be selected
    - Uncovered cells remain as fallback candidates
    - Deterministic: same ICAO + same registry state = same K cells
    - Well-distributed: SHA-256 ensures spread among covered cells

    Args:
        icao: Aircraft ICAO hex address (e.g., "A1B2C3").
        k: Number of home cells (default from config).

    Returns:
        List of K H3 cell IDs, sorted by descending weighted score.
    """
    all_cells = _all_res2_cells()
    scored = [(cell, _weighted_score(icao, cell)) for cell in all_cells]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [cell for cell, _ in scored[:k]]


def home_cells_unweighted(icao: str, k: int = K_HOME_CELLS) -> list[str]:
    """Compute home cells WITHOUT coverage weighting (original algorithm).

    Useful for comparison benchmarks.
    """
    all_cells = _all_res2_cells()
    scored = [(cell, _rendezvous_weight(icao, cell)) for cell in all_cells]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [cell for cell, _ in scored[:k]]


def is_home_cell(icao: str, cell_id: str, k: int = K_HOME_CELLS) -> bool:
    """Check if a cell is one of the home cells for an ICAO."""
    return cell_id in home_cells(icao, k)


def nearest_home_cell(
    icao: str, query_lat: float, query_lng: float, k: int = K_HOME_CELLS
) -> list[str]:
    """Return home cells sorted by distance from query position (nearest first)."""
    cells = home_cells(icao, k)

    def dist_to_cell(cell_id: str) -> float:
        clat, clng = h3.cell_to_latlng(cell_id)
        return _haversine(query_lat, query_lng, clat, clng)

    return sorted(cells, key=dist_to_cell)


def _haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Haversine distance in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlng / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
