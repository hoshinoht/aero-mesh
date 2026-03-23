"""Air-to-air relay graph — aircraft acting as mesh relays over oceanic gaps."""

from __future__ import annotations

import networkx as nx

from mesh.core.config import AIRCRAFT_RADIO_HORIZON_KM
from mesh.core.types import Aircraft
from mesh.h3_utils.coverage import _haversine_km


def build_relay_graph(aircraft_positions: list[Aircraft]) -> nx.Graph:
    """Build a graph where nodes are aircraft (keyed by ICAO) and edges
    connect pairs within mutual radio horizon.

    Edge weight is the haversine distance in km.
    """
    G = nx.Graph()

    for ac in aircraft_positions:
        G.add_node(ac.icao, lat=ac.lat, lng=ac.lng, alt_ft=ac.alt_ft)

    n = len(aircraft_positions)
    for i in range(n):
        a = aircraft_positions[i]
        for j in range(i + 1, n):
            b = aircraft_positions[j]
            d = _haversine_km(a.lat, a.lng, b.lat, b.lng)
            if d <= AIRCRAFT_RADIO_HORIZON_KM:
                G.add_edge(a.icao, b.icao, weight=d, distance=d)

    return G


def find_relay_chain(
    relay_graph: nx.Graph,
    entry_pos: tuple[float, float],
    exit_pos: tuple[float, float],
) -> list[str]:
    """Find a chain of ICAO addresses relaying a message from *entry_pos* to
    *exit_pos* through the relay graph.

    1. Identify the aircraft nearest to *entry_pos* (entry relay).
    2. Identify the aircraft nearest to *exit_pos* (exit relay).
    3. Compute shortest path (by distance weight) between them.

    Returns an empty list when no path exists or the graph has no nodes.
    """
    if relay_graph.number_of_nodes() == 0:
        return []

    entry_icao = _nearest_aircraft(relay_graph, entry_pos)
    exit_icao = _nearest_aircraft(relay_graph, exit_pos)

    if entry_icao is None or exit_icao is None:
        return []

    if entry_icao == exit_icao:
        return [entry_icao]

    try:
        path: list[str] = nx.shortest_path(
            relay_graph, entry_icao, exit_icao, weight="weight"
        )
        return path
    except nx.NetworkXNoPath:
        return []


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------


def _nearest_aircraft(
    graph: nx.Graph, pos: tuple[float, float]
) -> str | None:
    """Return the ICAO of the aircraft node nearest to *(lat, lng)*."""
    best_icao: str | None = None
    best_dist = float("inf")
    lat, lng = pos

    for node, data in graph.nodes(data=True):
        d = _haversine_km(lat, lng, data["lat"], data["lng"])
        if d < best_dist:
            best_dist = d
            best_icao = node

    return best_icao
