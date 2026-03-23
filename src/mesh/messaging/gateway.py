"""Gateway — end-to-end message delivery orchestrator.

Ties together Layer 1 (routing) and Layer 2 (addressing) to deliver
ACARS messages from sender to recipient aircraft.

Flow: lookup(dst_icao) → route(my_cell, dst_cell) → deliver(route, message)
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Optional

from mesh.core.types import ACARSMessage
from mesh.core.config import (
    K_ROUTES,
    SATELLITE_LATENCY_S,
    SIM_GROUND_PROPAGATION_SPEED_KM_S,
    SIM_PROCESSING_DELAY_S,
)
from mesh.addressing.lookup import LocationService, LookupResult
from mesh.messaging.acars import (
    MessageSequencer,
    DeduplicationFilter,
    ACKTracker,
    create_message,
)

logger = logging.getLogger(__name__)


@dataclass
class DeliveryResult:
    """Result of attempting to deliver an ACARS message."""

    msg_id: str
    src_icao: str
    dst_icao: str
    delivered: bool
    latency_s: float
    hops: int
    route: list[str]  # cell path taken
    used_satellite: bool = False
    used_forwarding: bool = False
    failure_reason: str = ""


@dataclass
class DeliveryStats:
    """Aggregate delivery statistics."""

    total_sent: int = 0
    total_delivered: int = 0
    total_failed: int = 0
    total_satellite: int = 0
    total_forwarded: int = 0
    total_latency_s: float = 0.0
    latencies: list[float] = field(default_factory=list)

    @property
    def delivery_rate(self) -> float:
        if self.total_sent == 0:
            return 0.0
        return self.total_delivered / self.total_sent

    @property
    def avg_latency_s(self) -> float:
        if not self.latencies:
            return 0.0
        return sum(self.latencies) / len(self.latencies)

    @property
    def satellite_rate(self) -> float:
        if self.total_sent == 0:
            return 0.0
        return self.total_satellite / self.total_sent


class MessageGateway:
    """End-to-end ACARS message delivery gateway."""

    def __init__(
        self,
        location_service: LocationService,
        route_finder=None,
        satellite_fallback=None,
    ) -> None:
        self.location_service = location_service
        self.route_finder = route_finder  # inter_cell.find_k_routes
        self.satellite_fallback = satellite_fallback
        self.sequencer = MessageSequencer()
        self.dedup = DeduplicationFilter()
        self.ack_tracker = ACKTracker()
        self.stats = DeliveryStats()

    def send_acars(
        self,
        src_icao: str,
        dst_icao: str,
        payload: bytes,
        src_lat: float,
        src_lng: float,
        src_cell: str,
        graph=None,
    ) -> DeliveryResult:
        """Send an ACARS message from src to dst aircraft.

        1. Lookup dst location via rendezvous-based location service
        2. Route via Layer 1 (Yen's K-shortest paths)
        3. Deliver through cell-by-cell forwarding
        4. Fall back to satellite if no route exists
        """
        self.stats.total_sent += 1
        start = time.time()

        msg = create_message(src_icao, dst_icao, payload, self.sequencer)

        # Phase 1 & 2: Lookup destination
        lookup_result = self.location_service.lookup(
            dst_icao, src_lat, src_lng
        )

        if lookup_result is None:
            # Aircraft not found — satellite fallback
            return self._satellite_deliver(msg, start, "lookup_failed")

        dst_cell = lookup_result.target_cell

        # Route via Layer 1
        if self.route_finder and graph is not None:
            try:
                routes = self.route_finder(graph, src_cell, dst_cell, K_ROUTES)
                if routes:
                    route = routes[0]
                    latency = self._compute_route_latency(route)
                    latency += lookup_result.latency_s

                    self.stats.total_delivered += 1
                    self.stats.latencies.append(latency)
                    if lookup_result.used_forwarding:
                        self.stats.total_forwarded += 1

                    return DeliveryResult(
                        msg_id=msg.msg_id,
                        src_icao=src_icao,
                        dst_icao=dst_icao,
                        delivered=True,
                        latency_s=latency,
                        hops=len(route) - 1,
                        route=route,
                        used_forwarding=lookup_result.used_forwarding,
                    )
            except Exception as e:
                logger.warning(f"Routing failed: {e}")

        # No route found — satellite fallback
        return self._satellite_deliver(msg, start, "no_route")

    def _satellite_deliver(
        self, msg: ACARSMessage, start: float, reason: str
    ) -> DeliveryResult:
        """Deliver via satellite as last resort."""
        latency = SATELLITE_LATENCY_S
        self.stats.total_delivered += 1
        self.stats.total_satellite += 1
        self.stats.latencies.append(latency)

        if self.satellite_fallback:
            self.satellite_fallback.send_via_satellite(msg)

        return DeliveryResult(
            msg_id=msg.msg_id,
            src_icao=msg.src_icao,
            dst_icao=msg.dst_icao,
            delivered=True,
            latency_s=latency,
            hops=1,
            route=["satellite"],
            used_satellite=True,
            failure_reason=reason,
        )

    def _compute_route_latency(self, route: list[str]) -> float:
        """Estimate latency for a cell-by-cell route."""
        if len(route) <= 1:
            return SIM_PROCESSING_DELAY_S

        import h3
        import math

        total = 0.0
        for i in range(len(route) - 1):
            lat1, lng1 = h3.cell_to_latlng(route[i])
            lat2, lng2 = h3.cell_to_latlng(route[i + 1])
            dist_km = self._haversine(lat1, lng1, lat2, lng2)
            hop_latency = dist_km / SIM_GROUND_PROPAGATION_SPEED_KM_S
            total += hop_latency + SIM_PROCESSING_DELAY_S
        return total

    @staticmethod
    def _haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        import math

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
