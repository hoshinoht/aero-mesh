"""Forwarding pointers — short-lived redirects during cell transitions.

When aircraft X moves from cell A to cell B, cell A maintains a forwarding
pointer so messages arriving at A for X get forwarded to B. These expire
after a short TTL (default 5 min) since all home cells will eventually
receive the updated binding.
"""

from __future__ import annotations

import time
import threading
from typing import Optional

from mesh.core.types import ForwardingPointer
from mesh.core.config import FORWARDING_TTL


class ForwardingTable:
    """Thread-safe table of forwarding pointers."""

    def __init__(self) -> None:
        self._pointers: dict[str, ForwardingPointer] = {}
        self._lock = threading.Lock()

    def add(
        self,
        icao: str,
        old_cell: str,
        new_cell: str,
        ttl: int = FORWARDING_TTL,
    ) -> ForwardingPointer:
        """Create a forwarding pointer for a cell transition."""
        pointer = ForwardingPointer(
            icao=icao,
            old_cell=old_cell,
            new_cell=new_cell,
            created_at=time.time(),
            ttl=ttl,
        )
        with self._lock:
            self._pointers[icao] = pointer
        return pointer

    def get(self, icao: str) -> Optional[ForwardingPointer]:
        """Get forwarding pointer for an ICAO, or None if expired/missing."""
        with self._lock:
            pointer = self._pointers.get(icao)
            if pointer is None:
                return None
            if self._is_expired(pointer):
                del self._pointers[icao]
                return None
            return pointer

    def remove(self, icao: str) -> bool:
        """Explicitly remove a forwarding pointer."""
        with self._lock:
            if icao in self._pointers:
                del self._pointers[icao]
                return True
            return False

    def purge_expired(self) -> int:
        """Remove all expired pointers. Returns count removed."""
        with self._lock:
            expired = [
                icao
                for icao, p in self._pointers.items()
                if self._is_expired(p)
            ]
            for icao in expired:
                del self._pointers[icao]
            return len(expired)

    def count(self) -> int:
        with self._lock:
            return len(self._pointers)

    def _is_expired(self, pointer: ForwardingPointer) -> bool:
        return time.time() > pointer.created_at + pointer.ttl
