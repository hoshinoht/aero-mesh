"""Satellite fallback — last-resort message delivery via satellite link."""

from __future__ import annotations

import time

from mesh.core.config import SATELLITE_COST_PER_MSG, SATELLITE_LATENCY_S
from mesh.core.types import ACARSMessage


class SatelliteFallback:
    """Simulates satellite-based message delivery.

    Tracks cumulative cost and message count so the simulation can measure
    how often (and how expensively) the mesh falls back to satellite.
    """

    def __init__(self) -> None:
        self._total_cost: float = 0.0
        self._total_messages: int = 0

    # -- public API ---------------------------------------------------------

    def send_via_satellite(self, message: ACARSMessage) -> float:
        """Simulate delivering *message* via satellite.

        Returns the simulated delivery timestamp (current time + satellite
        latency).
        """
        self._total_messages += 1
        self._total_cost += SATELLITE_COST_PER_MSG
        delivery_time = time.time() + SATELLITE_LATENCY_S
        return delivery_time

    @property
    def total_cost(self) -> float:
        """Cumulative cost (USD) of all satellite messages sent."""
        return self._total_cost

    @property
    def total_messages(self) -> int:
        """Total number of messages routed via satellite."""
        return self._total_messages

    def reset_metrics(self) -> None:
        """Reset cost and message counters to zero."""
        self._total_cost = 0.0
        self._total_messages = 0
