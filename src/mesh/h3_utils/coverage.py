"""H3 coverage utilities — disk queries, gap detection, distances."""

from __future__ import annotations

import math

import h3

from mesh.core.config import H3_RES_INTER


# ---------------------------------------------------------------------------
# Haversine helper
# ---------------------------------------------------------------------------

_EARTH_RADIUS_KM = 6371.0


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in km between two (lat, lng) pairs (degrees)."""
    lat1, lng1, lat2, lng2 = (math.radians(v) for v in (lat1, lng1, lat2, lng2))
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_all_res2_cells() -> list[str]:
    """Return every H3 res-2 cell on the planet (~5882 cells).

    Built by expanding all res-0 base cells to their res-2 children.
    """
    res0 = h3.get_res0_cells()
    cells: list[str] = []
    for base in res0:
        cells.extend(h3.cell_to_children(base, H3_RES_INTER))
    return cells


def cells_in_disk(lat: float, lng: float, radius_km: float, res: int) -> list[str]:
    """Return all H3 cells of *res* whose centres lie within *radius_km* of
    the given point.

    Uses ``h3.grid_disk`` with a generous k-ring, then filters by haversine.
    """
    center_cell = h3.latlng_to_cell(lat, lng, res)

    # Estimate k:  average hex edge length at res-2 is ~107 km.
    # We use a conservative multiplier so the ring is large enough.
    avg_edge_km = _avg_edge_length_km(res)
    k = max(1, int(math.ceil(radius_km / avg_edge_km)) + 1)

    candidates = h3.grid_disk(center_cell, k)
    result: list[str] = []
    for cell in candidates:
        clat, clng = h3.cell_to_latlng(cell)
        if _haversine_km(lat, lng, clat, clng) <= radius_km:
            result.append(cell)
    return result


def distance_between_cells(cell_a: str, cell_b: str) -> float:
    """Haversine distance in km between the centres of two cells."""
    lat_a, lng_a = h3.cell_to_latlng(cell_a)
    lat_b, lng_b = h3.cell_to_latlng(cell_b)
    return _haversine_km(lat_a, lng_a, lat_b, lng_b)


def find_cell_gaps(station_cells: set[str]) -> list[str]:
    """Return all res-2 cells that have NO ground-station coverage.

    *station_cells* is the set of res-2 cell IDs that contain at least one
    ground station.
    """
    all_cells = get_all_res2_cells()
    return [c for c in all_cells if c not in station_cells]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_EDGE_LENGTH_KM: dict[int, float] = {
    0: 1107.71,
    1: 418.68,
    2: 158.24,
    3: 59.81,
    4: 22.61,
    5: 8.54,
    6: 3.23,
    7: 1.22,
    8: 0.46,
    9: 0.17,
    10: 0.065,
    11: 0.025,
    12: 0.009,
    13: 0.003,
    14: 0.001,
    15: 0.0005,
}


def _avg_edge_length_km(res: int) -> float:
    """Approximate average edge length (km) for a given H3 resolution."""
    return _EDGE_LENGTH_KM.get(res, 0.001)
