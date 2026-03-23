"""H3 hierarchy utilities — resolution traversal and cell introspection."""

from __future__ import annotations

import h3


def cell_at_res(lat: float, lng: float, res: int) -> str:
    """Return the H3 cell index string for a (lat, lng) at the given resolution."""
    return h3.latlng_to_cell(lat, lng, res)


def parent_cell(cell_id: str, target_res: int) -> str:
    """Return the parent cell at a coarser resolution.

    Raises ValueError if *target_res* is not strictly coarser than the cell's
    current resolution.
    """
    current_res = h3.get_resolution(cell_id)
    if target_res >= current_res:
        raise ValueError(
            f"target_res ({target_res}) must be coarser (smaller) than "
            f"current resolution ({current_res})"
        )
    return h3.cell_to_parent(cell_id, target_res)


def children_cells(cell_id: str, target_res: int) -> list[str]:
    """Return all child cells at a finer resolution.

    Raises ValueError if *target_res* is not strictly finer than the cell's
    current resolution.
    """
    current_res = h3.get_resolution(cell_id)
    if target_res <= current_res:
        raise ValueError(
            f"target_res ({target_res}) must be finer (larger) than "
            f"current resolution ({current_res})"
        )
    return list(h3.cell_to_children(cell_id, target_res))


def cell_center(cell_id: str) -> tuple[float, float]:
    """Return the (lat, lng) center of a cell."""
    lat, lng = h3.cell_to_latlng(cell_id)
    return (lat, lng)


def cell_resolution(cell_id: str) -> int:
    """Return the resolution of a cell."""
    return h3.get_resolution(cell_id)
