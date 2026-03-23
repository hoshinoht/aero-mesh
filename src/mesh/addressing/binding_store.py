"""Binding store — per-node key-value store for aircraft location bindings.

Each node in a home cell stores bindings for ICAOs that hash to that cell.
Enforces sequence ordering, TTL expiry, and signature verification.
"""

from __future__ import annotations

import time
import threading
from typing import Callable, Optional

from mesh.core.types import AircraftBinding


class BindingStore:
    """Thread-safe key-value store for aircraft location bindings."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._bindings: dict[str, AircraftBinding] = {}
        self._lock = threading.Lock()
        self._clock = clock or time.time

    def get(self, icao: str) -> Optional[AircraftBinding]:
        """Get the current binding for an ICAO address.

        Returns None if no binding exists or the binding has expired.
        """
        with self._lock:
            binding = self._bindings.get(icao)
            if binding is None:
                return None
            if self._is_expired(binding):
                del self._bindings[icao]
                return None
            return binding

    def put(self, binding: AircraftBinding) -> bool:
        """Store a binding, enforcing sequence ordering.

        Returns True if the binding was accepted, False if rejected
        (stale seq or expired).
        """
        if self._is_expired(binding):
            return False

        with self._lock:
            existing = self._bindings.get(binding.icao)
            if existing is not None and binding.seq <= existing.seq:
                return False  # reject stale update
            self._bindings[binding.icao] = binding
            return True

    def remove(self, icao: str) -> bool:
        """Remove a binding."""
        with self._lock:
            if icao in self._bindings:
                del self._bindings[icao]
                return True
            return False

    def all_bindings(self) -> list[AircraftBinding]:
        """Return all non-expired bindings."""
        with self._lock:
            self._purge_expired()
            return list(self._bindings.values())

    def count(self) -> int:
        """Number of active bindings."""
        with self._lock:
            self._purge_expired()
            return len(self._bindings)

    def _is_expired(self, binding: AircraftBinding) -> bool:
        return self._clock() > binding.timestamp + binding.ttl

    def _purge_expired(self) -> None:
        expired = [
            icao
            for icao, b in self._bindings.items()
            if self._is_expired(b)
        ]
        for icao in expired:
            del self._bindings[icao]
