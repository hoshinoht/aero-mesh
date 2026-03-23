"""Lookup — two-phase RREQ/RREP location discovery and route establishment.

Phase 1 (Location Discovery):
    hash(icao) → Set S of home cells
    RREQ → Set S → get latest_h3 cell

Phase 2 (Route Establishment):
    RREQ → latest_h3 cell
    RREP ← aircraft → route established
"""

from __future__ import annotations

import time
from typing import Optional
from dataclasses import dataclass

from mesh.core.types import RREQ, RREP, AircraftBinding
from mesh.addressing.rendezvous import home_cells, nearest_home_cell
from mesh.addressing.binding_store import BindingStore
from mesh.addressing.forwarding import ForwardingTable


@dataclass
class LookupResult:
    """Result of the two-phase lookup process."""

    target_icao: str
    target_cell: str  # resolved cell where aircraft is
    route: list[str]  # cell path from source to target
    hops: int
    latency_s: float  # total lookup time
    used_forwarding: bool  # whether a forwarding pointer was used
    phase1_cell: str = ""  # home cell that answered


class LocationService:
    """Distributed location service using rendezvous hashing + RREQ/RREP."""

    def __init__(self) -> None:
        # Each node has its own binding store
        self.binding_store = BindingStore()
        self.forwarding_table = ForwardingTable()
        # Track lookup metrics
        self.total_lookups = 0
        self.successful_lookups = 0
        self.forwarded_lookups = 0

    def register(self, binding: AircraftBinding) -> bool:
        """Store a binding (called when a location update arrives at a home cell)."""
        return self.binding_store.put(binding)

    def lookup(
        self,
        target_icao: str,
        requester_lat: float,
        requester_lng: float,
        all_stores: dict[str, BindingStore] | None = None,
    ) -> Optional[LookupResult]:
        """Execute two-phase lookup for an aircraft.

        Phase 1: Query home cells for current location.
        Phase 2: Confirm reachability at that cell.

        In simulation, `all_stores` maps cell_id → BindingStore for that cell's nodes.
        """
        self.total_lookups += 1
        start = time.time()

        # Phase 1: Location Discovery
        # Sort home cells by distance from requester
        sorted_homes = nearest_home_cell(target_icao, requester_lat, requester_lng)

        target_cell = None
        phase1_cell = ""
        used_forwarding = False

        for home_cell in sorted_homes:
            # Send RREQ to home cell
            rreq = RREQ(
                src_icao="",
                target_icao=target_icao,
                src_cell=home_cell,
            )

            # Check binding store at home cell
            if all_stores and home_cell in all_stores:
                binding = all_stores[home_cell].get(target_icao)
            else:
                binding = self.binding_store.get(target_icao)

            if binding is not None:
                target_cell = binding.current_cell
                phase1_cell = home_cell
                break

            # Check forwarding table
            forwarded = self.forwarding_table.get(target_icao)
            if forwarded is not None:
                target_cell = forwarded.new_cell
                phase1_cell = home_cell
                used_forwarding = True
                break

        if target_cell is None:
            return None  # aircraft not found

        # Phase 2: Route Establishment
        # Send RREQ to the target cell, get RREP back
        rrep = RREP(
            request_id=rreq.request_id,
            target_icao=target_icao,
            target_cell=target_cell,
            timestamp=time.time(),
        )

        latency = time.time() - start
        self.successful_lookups += 1
        if used_forwarding:
            self.forwarded_lookups += 1

        return LookupResult(
            target_icao=target_icao,
            target_cell=target_cell,
            route=rrep.route,
            hops=rrep.hop_count,
            latency_s=latency,
            used_forwarding=used_forwarding,
            phase1_cell=phase1_cell,
        )

    @property
    def success_rate(self) -> float:
        if self.total_lookups == 0:
            return 0.0
        return self.successful_lookups / self.total_lookups
