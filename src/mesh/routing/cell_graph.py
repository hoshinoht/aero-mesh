"""Layer 1 inter-cell graph — H3 res-2 hexagonal cell graph with weighted edges."""

from __future__ import annotations

from collections import defaultdict

import h3
import networkx as nx

from mesh.core.config import (
    WEIGHT_ALPHA,
    WEIGHT_BETA,
    WEIGHT_GAMMA,
    WEIGHT_DELTA,
)
from mesh.core.types import GroundStation
from mesh.h3_utils.coverage import distance_between_cells


def station_count_per_cell(stations: list[GroundStation]) -> dict[str, int]:
    """Return a dict mapping res-2 cell IDs to the number of ground stations
    they contain."""
    counts: dict[str, int] = defaultdict(int)
    for s in stations:
        counts[s.cell_res2] += 1
    return dict(counts)


def build_cell_graph(stations: list[GroundStation]) -> nx.Graph:
    """Build a NetworkX graph whose nodes are H3 res-2 cells and whose edges
    follow H3 adjacency (each hex has up to 6 neighbours).

    Edge weight formula:
        w(u, v) = alpha * distance
                 + beta  * (1 / min_station_count)
                 + gamma * relay_penalty
                 + delta * congestion

    Initial congestion is 0 for every edge; relay_penalty is 1 when either
    endpoint has no ground station, 0 otherwise.
    """
    counts = station_count_per_cell(stations)

    # Collect the set of cells that are relevant: every cell that has a
    # station, plus their immediate H3 neighbours (so we can route through
    # gap cells).
    cell_set: set[str] = set(counts.keys())
    for cell in list(cell_set):
        cell_set.update(h3.grid_ring(cell, 1))

    G = nx.Graph()

    for cell in cell_set:
        G.add_node(cell, station_count=counts.get(cell, 0))

    for cell in cell_set:
        neighbours = h3.grid_ring(cell, 1)
        for nb in neighbours:
            if nb not in cell_set:
                continue
            if G.has_edge(cell, nb):
                continue  # already added from the other direction

            dist = distance_between_cells(cell, nb)
            sc_u = counts.get(cell, 0)
            sc_v = counts.get(nb, 0)
            min_sc = max(min(sc_u, sc_v), 1)  # avoid division by zero
            relay = 1.0 if (sc_u == 0 or sc_v == 0) else 0.0
            congestion = 0.0

            weight = (
                WEIGHT_ALPHA * dist
                + WEIGHT_BETA * (1.0 / min_sc)
                + WEIGHT_GAMMA * relay
                + WEIGHT_DELTA * congestion
            )

            G.add_edge(
                cell,
                nb,
                weight=weight,
                distance=dist,
                relay_penalty=relay,
                congestion=congestion,
            )

    return G


def update_edge_weights(
    graph: nx.Graph,
    station_counts: dict[str, int],
    congestion: dict[tuple[str, str], float],
) -> None:
    """Recompute edge weights in-place given updated station counts and
    congestion values.

    *congestion* maps ``(cell_a, cell_b)`` pairs to a float >= 0.
    """
    for u, v, data in graph.edges(data=True):
        sc_u = station_counts.get(u, 0)
        sc_v = station_counts.get(v, 0)
        min_sc = max(min(sc_u, sc_v), 1)
        relay = 1.0 if (sc_u == 0 or sc_v == 0) else 0.0
        cong = congestion.get((u, v), congestion.get((v, u), 0.0))

        data["weight"] = (
            WEIGHT_ALPHA * data["distance"]
            + WEIGHT_BETA * (1.0 / min_sc)
            + WEIGHT_GAMMA * relay
            + WEIGHT_DELTA * cong
        )
        data["relay_penalty"] = relay
        data["congestion"] = cong

    # Also update node attributes
    for node in graph.nodes:
        graph.nodes[node]["station_count"] = station_counts.get(node, 0)
