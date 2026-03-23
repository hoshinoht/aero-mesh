"""Registration — ground stations generate signed location updates.

When an aircraft enters a cell, ground stations verify its position via MLAT
and send signed location updates to the aircraft's K home cells.
"""

from __future__ import annotations

import hashlib
import time
from typing import Optional

from mesh.core.types import (
    AircraftBinding,
    GroundStation,
    LocationUpdate,
    MLATFix,
)
from mesh.core.config import BINDING_TTL, K_HOME_CELLS
from mesh.addressing.rendezvous import home_cells


def create_location_update(
    station: GroundStation,
    mlat_fix: MLATFix,
    current_cell: str,
    seq: int,
) -> LocationUpdate:
    """Create a signed location update from a ground station.

    The ground station attests that it verified the aircraft's position
    via MLAT (not trusting self-reported ADS-B alone).
    """
    update = LocationUpdate(
        icao=mlat_fix.icao,
        current_cell=current_cell,
        seq=seq,
        timestamp=time.time(),
        attesting_station=station.id,
    )
    # Sign the update (simplified — in production, use station's private key)
    update.signature = _sign_update(update, station)
    return update


def update_to_binding(update: LocationUpdate) -> AircraftBinding:
    """Convert a LocationUpdate to an AircraftBinding for storage."""
    return AircraftBinding(
        icao=update.icao,
        current_cell=update.current_cell,
        seq=update.seq,
        timestamp=update.timestamp,
        attesting_station=update.attesting_station,
        signature=update.signature,
        ttl=BINDING_TTL,
    )


def get_target_home_cells(icao: str, k: int = K_HOME_CELLS) -> list[str]:
    """Get the home cells that should receive a location update."""
    return home_cells(icao, k)


def _sign_update(update: LocationUpdate, station: GroundStation) -> bytes:
    """Sign a location update (simplified HMAC-based signature).

    In production, this would use asymmetric crypto (Ed25519).
    """
    msg = f"{update.icao}:{update.current_cell}:{update.seq}:{update.timestamp}"
    return hashlib.sha256(
        msg.encode() + station.public_key
    ).digest()


def verify_signature(
    binding: AircraftBinding,
    station_keys: dict[str, bytes],
) -> bool:
    """Verify a binding's signature against known station public keys."""
    key = station_keys.get(binding.attesting_station)
    if key is None:
        return False
    msg = f"{binding.icao}:{binding.current_cell}:{binding.seq}:{binding.timestamp}"
    expected = hashlib.sha256(msg.encode() + key).digest()
    return binding.signature == expected
