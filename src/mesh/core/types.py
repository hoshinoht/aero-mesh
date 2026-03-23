"""Core data types for the aero-mesh network."""

from __future__ import annotations

import uuid
import time
from dataclasses import dataclass, field
from enum import Enum, auto


@dataclass
class GroundStation:
    """A ground station participating in the mesh network."""

    id: str
    lat: float
    lng: float
    cell_res2: str  # H3 res-2 cell this station is in
    cell_res5: str  # H3 res-5 cell (for intra-cell mesh)
    public_key: bytes = b""


@dataclass
class Aircraft:
    """An aircraft in the simulation."""

    icao: str
    lat: float
    lng: float
    alt_ft: float  # altitude in feet
    heading: float  # degrees true north
    speed_kts: float  # ground speed in knots
    cell_res2: str = ""  # current H3 res-2 cell

    @property
    def speed_kmh(self) -> float:
        return self.speed_kts * 1.852


@dataclass
class CellAddress:
    """An H3 cell address at a specific resolution."""

    cell_id: str
    resolution: int


@dataclass
class AircraftBinding:
    """Location binding stored at home cells."""

    icao: str
    current_cell: str  # H3 res-2 cell ID
    seq: int
    timestamp: float
    attesting_station: str  # ID of ground station that verified via MLAT
    signature: bytes = b""
    ttl: int = 1800  # seconds until expiry

    @property
    def expired(self) -> bool:
        return time.time() > self.timestamp + self.ttl


@dataclass
class ForwardingPointer:
    """Short-lived pointer during cell transitions."""

    icao: str
    old_cell: str
    new_cell: str
    created_at: float
    ttl: int = 300  # 5 minutes

    @property
    def expired(self) -> bool:
        return time.time() > self.created_at + self.ttl


class MessageType(Enum):
    ACARS = auto()
    RREQ = auto()
    RREP = auto()
    LOCATION_UPDATE = auto()
    FORWARDING = auto()


@dataclass
class ACARSMessage:
    """An ACARS message to be delivered."""

    msg_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    src_icao: str = ""
    dst_icao: str = ""
    payload: bytes = b""
    seq: int = 0
    timestamp: float = field(default_factory=time.time)
    ttl: int = 300
    ack_required: bool = True


@dataclass
class RREQ:
    """Route Request — queries for aircraft location or establishes route."""

    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    src_icao: str = ""
    target_icao: str = ""
    src_cell: str = ""  # originator's cell
    hop_count: int = 0
    timestamp: float = field(default_factory=time.time)
    ttl: int = 60


@dataclass
class RREP:
    """Route Reply — response with aircraft location / route confirmation."""

    request_id: str = ""  # matches the RREQ
    target_icao: str = ""
    target_cell: str = ""  # cell where aircraft currently is
    hop_count: int = 0
    timestamp: float = field(default_factory=time.time)
    route: list[str] = field(default_factory=list)  # cell path back to requester


@dataclass
class LocationUpdate:
    """Signed location update sent to home cells."""

    icao: str = ""
    current_cell: str = ""
    seq: int = 0
    timestamp: float = field(default_factory=time.time)
    attesting_station: str = ""
    signature: bytes = b""


@dataclass
class MLATFix:
    """Position fix from multilateration."""

    icao: str
    lat: float
    lng: float
    alt_m: float
    timestamp: float
    num_stations: int
    residual_error: float  # meters
    station_ids: list[str] = field(default_factory=list)


class SpoofStatus(Enum):
    CLEAN = auto()
    SUSPECT = auto()
    SPOOFED = auto()


@dataclass
class SpoofCheckResult:
    """Result of ADS-B crosscheck against MLAT."""

    icao: str
    status: SpoofStatus
    divergence_km: float
    mlat_position: tuple[float, float, float]  # lat, lng, alt
    adsb_position: tuple[float, float, float]
    confidence: float  # 0.0 to 1.0


@dataclass
class SimEvent:
    """A discrete simulation event."""

    time: float
    event_type: str
    data: dict = field(default_factory=dict)

    def __lt__(self, other: SimEvent) -> bool:
        return self.time < other.time
