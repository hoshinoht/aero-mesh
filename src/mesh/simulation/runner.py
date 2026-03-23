"""Discrete event simulation runner — realistic physics model.

Models: flight phases, altitude-dependent radio horizon, station range limits,
GDOP-dependent MLAT accuracy, per-hop routing with queueing, station failures,
and proper oceanic/continental classification.
"""

from __future__ import annotations

import heapq
import logging
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field

import h3

from mesh.core.types import (
    AircraftBinding,
    GroundStation,
    MLATFix,
    SimEvent,
)
from mesh.core.config import (
    H3_RES_INTER,
    BINDING_TTL,
    SATELLITE_LATENCY_S,
    SPOOF_THRESHOLD_KM,
    AIRCRAFT_RADIO_HORIZON_KM,
)
from mesh.addressing.rendezvous import home_cells, init_registry_from_stations
from mesh.addressing.binding_store import BindingStore
from mesh.addressing.forwarding import ForwardingTable
from mesh.simulation.scenario import (
    Scenario,
    FlightRoute,
    Waypoint,
    generate_random_icao,
    haversine_km,
    is_land,
    radio_horizon_km,
    station_range_km,
)
from mesh.simulation.metrics import (
    MetricsCollector,
    MessageMetric,
    HandoffMetric,
    SpoofMetric,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Propagation model constants
# ---------------------------------------------------------------------------

# Speed of light in fiber/copper is ~200,000 km/s (2/3 c)
FIBER_PROPAGATION_KM_S = 200_000.0
# Radio propagation is near c
RADIO_PROPAGATION_KM_S = 299_792.0
# Processing/queueing delay per station hop
STATION_PROCESSING_DELAY_S = 0.002  # 2ms per hop
# Protocol overhead per cell boundary crossing
CELL_HANDOVER_DELAY_S = 0.005  # 5ms
# Lookup round-trip (query home cell + response)
LOOKUP_BASE_DELAY_S = 0.010  # 10ms base
# Station queue service rate (messages per second per station)
STATION_CAPACITY_MSG_S = 1000.0
# Satellite RTT components
SATELLITE_UPLINK_S = 0.270  # GEO orbit ~270ms one-way
SATELLITE_PROCESSING_S = 0.050
SATELLITE_DOWNLINK_S = 0.270
SATELLITE_TOTAL_S = SATELLITE_UPLINK_S + SATELLITE_PROCESSING_S + SATELLITE_DOWNLINK_S + random.uniform(0, 5)


# ---------------------------------------------------------------------------
# GDOP (Geometric Dilution of Precision) model
# ---------------------------------------------------------------------------

def compute_gdop(ac_lat: float, ac_lng: float, stations: list[GroundStation]) -> float:
    """Compute simplified GDOP from station geometry.

    Lower GDOP = better accuracy. GDOP depends on how spread out the
    stations are around the aircraft. Ideal GDOP ~1.0, poor > 6.0.
    """
    if len(stations) < 3:
        return 99.0  # can't fix

    # Compute bearings from aircraft to each station
    bearings = []
    for s in stations:
        dlng = math.radians(s.lng - ac_lng)
        lat1_r = math.radians(ac_lat)
        lat2_r = math.radians(s.lat)
        x = math.sin(dlng) * math.cos(lat2_r)
        y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlng)
        bearings.append(math.atan2(x, y))

    # Angular spread: compute variance of bearing differences
    bearings.sort()
    max_gap = 0.0
    for i in range(len(bearings)):
        gap = bearings[(i + 1) % len(bearings)] - bearings[i]
        if gap < 0:
            gap += 2 * math.pi
        max_gap = max(max_gap, gap)

    # GDOP approximation: well-spread stations → low GDOP
    # If all stations are in one direction (max_gap near 2π), GDOP is high
    angular_coverage = 2 * math.pi - max_gap  # radians covered
    if angular_coverage < 0.5:
        return 10.0 + (0.5 - angular_coverage) * 20
    gdop = 1.0 / (angular_coverage / math.pi)  # 1.0 for π coverage, 0.5 for 2π
    return max(1.0, min(gdop * (3.0 / len(stations)), 20.0))


def mlat_accuracy_m(gdop: float, n_stations: int) -> float:
    """MLAT position accuracy in meters given GDOP and station count.

    Base accuracy ~30m with GDOP=1 and 4+ stations.
    Degrades with higher GDOP and fewer stations.
    """
    base = 30.0  # meters, best case
    gdop_factor = gdop
    station_factor = max(1.0, 4.0 / n_stations)
    return base * gdop_factor * station_factor


# ---------------------------------------------------------------------------
# Aircraft state
# ---------------------------------------------------------------------------

@dataclass
class SimAircraft:
    """Full aircraft state during simulation."""

    icao: str
    route: FlightRoute
    waypoint_idx: int = 0
    current_cell: str = ""
    seq: int = 0
    lat: float = 0.0
    lng: float = 0.0
    alt_ft: float = 0.0
    speed_kts: float = 0.0
    phase: str = "ground"
    heading: float = 0.0
    last_registered_cell: str = ""


# ---------------------------------------------------------------------------
# Simulation runner
# ---------------------------------------------------------------------------

class SimulationRunner:
    """Realistic discrete event simulation of the aero-mesh network."""

    def __init__(self, scenario: Scenario, seed: int = 42) -> None:
        self.scenario = scenario
        self.rng = random.Random(seed)

        self._events: list[SimEvent] = []
        self.sim_time = 0.0

        # Network state
        self.stations = list(scenario.ground_stations)
        self.failed_stations: set[str] = set()
        self.stations_by_cell: dict[str, list[GroundStation]] = {}
        self._rebuild_station_index()

        # Initialize coverage registry so home cells prefer cells with stations
        init_registry_from_stations(self.stations)

        # Sim clock for binding stores
        self._sim_clock = lambda: self.sim_time
        self.cell_stores: dict[str, BindingStore] = {}
        self.forwarding_tables: dict[str, ForwardingTable] = {}

        # Per-station queueing
        self.station_queue_depth: dict[str, int] = defaultdict(int)

        # Aircraft
        self.aircraft: dict[str, SimAircraft] = {}

        # Metrics
        self.metrics = MetricsCollector()

    def _rebuild_station_index(self) -> None:
        """Rebuild station-by-cell index, excluding failed stations."""
        self.stations_by_cell.clear()
        for gs in self.stations:
            if gs.id not in self.failed_stations:
                self.stations_by_cell.setdefault(gs.cell_res2, []).append(gs)

    def setup(self) -> None:
        """Initialize simulation: place aircraft, schedule events."""
        for i, flight in enumerate(self.scenario.flights):
            icao = generate_random_icao()
            wp = flight.full_waypoints[0] if flight.full_waypoints else None
            lat, lng = flight.waypoints[0]
            cell = h3.latlng_to_cell(lat, lng, H3_RES_INTER)

            ac = SimAircraft(
                icao=icao,
                route=flight,
                waypoint_idx=0,
                current_cell=cell,
                lat=lat,
                lng=lng,
                alt_ft=wp.alt_ft if wp else 0,
                speed_kts=wp.speed_kts if wp else 0,
                phase=wp.phase if wp else "ground",
            )
            self.aircraft[icao] = ac

            # Initial registration
            self._schedule(0.5, "mlat_fix", {"icao": icao})
            # First move — use actual flight profile timing
            if len(flight.full_waypoints) > 1:
                dt = flight.full_waypoints[1].elapsed_s - flight.full_waypoints[0].elapsed_s
                self._schedule(max(dt, 1.0), "aircraft_move", {"icao": icao})
            else:
                self._schedule(60.0, "aircraft_move", {"icao": icao})

            # Schedule ACARS messages with phase-dependent rates
            self._schedule_next_message(ac, initial=True)

        # Spoof targets
        for spoof_icao in self.scenario.spoof_targets:
            if spoof_icao not in self.aircraft:
                flight = self.scenario.flights[0]
                lat, lng = flight.waypoints[0]
                cell = h3.latlng_to_cell(lat, lng, H3_RES_INTER)
                ac = SimAircraft(icao=spoof_icao, route=flight, current_cell=cell, lat=lat, lng=lng)
                self.aircraft[spoof_icao] = ac
                self._schedule(0.5, "mlat_fix", {"icao": spoof_icao})
                self._schedule(60.0, "aircraft_move", {"icao": spoof_icao})
            self._schedule(self.rng.uniform(30.0, 120.0), "spoof_attempt", {"icao": spoof_icao})

        # Station failure event
        if self.scenario.station_failure_rate > 0:
            self._schedule(self.scenario.station_failure_time_s, "station_failure", {})

    def run(self, max_time: float | None = None) -> MetricsCollector:
        """Run the simulation."""
        max_t = max_time or self.scenario.duration_s
        self.setup()

        while self._events:
            event = heapq.heappop(self._events)
            if event.time > max_t:
                break
            self.sim_time = event.time
            self._process_event(event)

        return self.metrics

    def _schedule(self, delay: float, event_type: str, data: dict) -> None:
        heapq.heappush(self._events, SimEvent(self.sim_time + delay, event_type, data))

    def _process_event(self, event: SimEvent) -> None:
        handlers = {
            "aircraft_move": self._handle_move,
            "mlat_fix": self._handle_mlat_fix,
            "send_message": self._handle_send_message,
            "spoof_attempt": self._handle_spoof,
            "station_failure": self._handle_station_failure,
        }
        handler = handlers.get(event.event_type)
        if handler:
            handler(event.data)

    # -----------------------------------------------------------------------
    # Aircraft movement with full flight profile
    # -----------------------------------------------------------------------

    def _handle_move(self, data: dict) -> None:
        icao = data["icao"]
        ac = self.aircraft.get(icao)
        if ac is None:
            return

        ac.waypoint_idx += 1
        if ac.waypoint_idx >= len(ac.route.waypoints):
            return

        lat, lng = ac.route.waypoints[ac.waypoint_idx]
        new_cell = h3.latlng_to_cell(lat, lng, H3_RES_INTER)
        old_cell = ac.current_cell

        # Update aircraft state from flight profile
        if ac.waypoint_idx < len(ac.route.full_waypoints):
            wp = ac.route.full_waypoints[ac.waypoint_idx]
            ac.alt_ft = wp.alt_ft
            ac.speed_kts = wp.speed_kts
            ac.phase = wp.phase

        # Compute heading
        if ac.waypoint_idx + 1 < len(ac.route.waypoints):
            next_lat, next_lng = ac.route.waypoints[ac.waypoint_idx + 1]
            ac.heading = self._bearing(lat, lng, next_lat, next_lng)

        ac.lat = lat
        ac.lng = lng

        # Cell transition
        if new_cell != old_cell:
            self._handle_cell_transition(ac, old_cell, new_cell)
        ac.current_cell = new_cell

        # Schedule next move from flight profile
        if ac.waypoint_idx + 1 < len(ac.route.full_waypoints):
            curr_t = ac.route.full_waypoints[ac.waypoint_idx].elapsed_s
            next_t = ac.route.full_waypoints[ac.waypoint_idx + 1].elapsed_s
            dt = max(next_t - curr_t, 1.0)
        else:
            dt = 60.0
        self._schedule(dt, "aircraft_move", {"icao": icao})

    def _handle_cell_transition(self, ac: SimAircraft, old_cell: str, new_cell: str) -> None:
        handoff_start = self.sim_time

        # Forwarding pointer
        ft = self.forwarding_tables.setdefault(old_cell, ForwardingTable())
        ft.add(ac.icao, old_cell, new_cell)

        # Check if new cell has stations (can register)
        new_cell_stations = self._reachable_stations(ac, new_cell)

        if len(new_cell_stations) >= 3:
            # Full MLAT available — register immediately
            ac.seq += 1
            self._register_at_home_cells(ac)
            handoff_time = self.rng.uniform(0.3, 1.5)
        elif len(new_cell_stations) >= 1:
            # Partial coverage — delayed registration with higher error
            ac.seq += 1
            self._register_at_home_cells(ac)
            handoff_time = self.rng.uniform(1.0, 5.0)
        else:
            # No coverage in new cell — can't register until next covered cell
            handoff_time = self.rng.uniform(5.0, 30.0)

        # Messages during handoff window
        n_msgs = self.rng.randint(0, 3)
        n_delivered = 0
        forwarding_used = False

        for _ in range(n_msgs):
            # Try to deliver via forwarding pointer
            fwd = ft.get(ac.icao)
            if fwd is not None:
                n_delivered += 1
                forwarding_used = True
            elif len(new_cell_stations) > 0:
                n_delivered += 1

        self.metrics.record_handoff(
            HandoffMetric(
                icao=ac.icao,
                old_cell=old_cell,
                new_cell=new_cell,
                handoff_time_s=handoff_time,
                messages_during_handoff=n_msgs,
                messages_delivered=n_delivered,
                forwarding_used=forwarding_used,
            )
        )

    # -----------------------------------------------------------------------
    # MLAT with GDOP-dependent accuracy and range limits
    # -----------------------------------------------------------------------

    def _reachable_stations(self, ac: SimAircraft, cell: str | None = None) -> list[GroundStation]:
        """Get stations in cell that can actually reach the aircraft given its altitude."""
        target_cell = cell or ac.current_cell
        cell_stations = self.stations_by_cell.get(target_cell, [])
        if not cell_stations:
            return []

        max_range = station_range_km(30.0, max(ac.alt_ft, 1000))
        reachable = []
        for s in cell_stations:
            d = haversine_km(ac.lat, ac.lng, s.lat, s.lng)
            if d <= max_range:
                reachable.append(s)
        return reachable

    def _handle_mlat_fix(self, data: dict) -> None:
        icao = data["icao"]
        ac = self.aircraft.get(icao)
        if ac is None:
            return

        reachable = self._reachable_stations(ac)
        n_stations = len(reachable)

        if n_stations == 0:
            # No coverage — schedule next attempt
            self._schedule(self.rng.uniform(15.0, 30.0), "mlat_fix", {"icao": icao})
            return

        # GDOP-dependent accuracy
        gdop = compute_gdop(ac.lat, ac.lng, reachable)
        if n_stations >= 3:
            error_m = mlat_accuracy_m(gdop, n_stations)
        elif n_stations == 2:
            error_m = self.rng.uniform(300.0, 1500.0) * gdop
        else:
            error_m = self.rng.uniform(1000.0, 5000.0)

        # Add noise proportional to error
        noise_lat = self.rng.gauss(0, error_m / 111000)
        noise_lng = self.rng.gauss(0, error_m / (111000 * max(math.cos(math.radians(ac.lat)), 0.01)))

        mlat_fix = MLATFix(
            icao=icao,
            lat=ac.lat + noise_lat,
            lng=ac.lng + noise_lng,
            alt_m=ac.alt_ft * 0.3048,
            timestamp=self.sim_time,
            num_stations=n_stations,
            residual_error=error_m,
            station_ids=[s.id for s in reachable[:n_stations]],
        )

        # Register only if sufficient coverage
        if n_stations >= 2:
            ac.seq += 1
            self._register_at_home_cells(ac)

        # Schedule next MLAT fix — rate depends on phase
        if ac.phase == "cruise":
            interval = self.rng.uniform(20.0, 45.0)
        elif ac.phase in ("climb", "descent"):
            interval = self.rng.uniform(10.0, 20.0)
        else:
            interval = self.rng.uniform(5.0, 15.0)
        self._schedule(interval, "mlat_fix", {"icao": icao})

    # -----------------------------------------------------------------------
    # Registration
    # -----------------------------------------------------------------------

    def _register_at_home_cells(self, ac: SimAircraft) -> None:
        target_cells = home_cells(ac.icao)
        station_id = self._nearest_station(ac) or "unknown"

        binding = AircraftBinding(
            icao=ac.icao,
            current_cell=ac.current_cell,
            seq=ac.seq,
            timestamp=self.sim_time,
            attesting_station=station_id,
            ttl=BINDING_TTL,
        )

        for cell in target_cells:
            if cell not in self.cell_stores:
                self.cell_stores[cell] = BindingStore(clock=self._sim_clock)
            self.cell_stores[cell].put(binding)

        ac.last_registered_cell = ac.current_cell

    # -----------------------------------------------------------------------
    # Message delivery with realistic latency model
    # -----------------------------------------------------------------------

    def _schedule_next_message(self, ac: SimAircraft, initial: bool = False) -> None:
        """Schedule next ACARS message with phase-dependent rate."""
        if ac.phase in ("ground",):
            interval = self.rng.uniform(30.0, 120.0)  # taxi: less frequent
        elif ac.phase in ("climb", "descent"):
            interval = self.rng.uniform(15.0, 45.0)  # higher rate during transitions
        else:
            interval = self.rng.uniform(30.0, 90.0)  # cruise: moderate

        if initial:
            interval = self.rng.uniform(5.0, 20.0)

        self._schedule(interval, "send_message", {"dst_icao": ac.icao})

    def _handle_send_message(self, data: dict) -> None:
        dst_icao = data["dst_icao"]
        ac = self.aircraft.get(dst_icao)
        if ac is None:
            return

        src_icao = data.get("src_icao", "GROUND")
        route_type = self._classify_route(ac)

        # Phase 1: Lookup via home cells
        target_cell = None
        lookup_latency = 0.0
        used_forwarding = False

        sorted_homes = home_cells(dst_icao)
        for hc in sorted_homes:
            store = self.cell_stores.get(hc)
            if store:
                binding = store.get(dst_icao)
                if binding:
                    target_cell = binding.current_cell
                    # Lookup latency: distance to home cell + response
                    hc_lat, hc_lng = h3.cell_to_latlng(hc)
                    lookup_dist = haversine_km(ac.lat, ac.lng, hc_lat, hc_lng)
                    lookup_latency = LOOKUP_BASE_DELAY_S + lookup_dist / FIBER_PROPAGATION_KM_S
                    break

            # Check forwarding
            ft = self.forwarding_tables.get(hc)
            if ft:
                fwd = ft.get(dst_icao)
                if fwd:
                    target_cell = fwd.new_cell
                    used_forwarding = True
                    hc_lat, hc_lng = h3.cell_to_latlng(hc)
                    lookup_latency = LOOKUP_BASE_DELAY_S * 2 + haversine_km(ac.lat, ac.lng, hc_lat, hc_lng) / FIBER_PROPAGATION_KM_S
                    break

        if target_cell is not None:
            # Phase 2: Route and deliver
            delivery_latency = self._compute_delivery_latency(ac, target_cell)
            total_latency = lookup_latency + delivery_latency

            # Check if destination cell has stations to deliver
            dst_stations = self.stations_by_cell.get(target_cell, [])
            delivered = len(dst_stations) > 0 or target_cell == ac.current_cell

            if not delivered:
                # No stations at destination — need satellite for last mile
                total_latency = lookup_latency + SATELLITE_UPLINK_S + SATELLITE_DOWNLINK_S
                self.metrics.record_message(
                    MessageMetric(
                        msg_id=f"msg-{len(self.metrics.message_metrics)}",
                        src_icao=src_icao, dst_icao=dst_icao,
                        delivered=True, latency_s=total_latency,
                        hops=1, used_satellite=True,
                        used_forwarding=used_forwarding,
                        route_type=route_type,
                        send_time=self.sim_time,
                        deliver_time=self.sim_time + total_latency,
                    )
                )
            else:
                self.metrics.record_message(
                    MessageMetric(
                        msg_id=f"msg-{len(self.metrics.message_metrics)}",
                        src_icao=src_icao, dst_icao=dst_icao,
                        delivered=True, latency_s=total_latency,
                        hops=self._estimate_hops(ac.current_cell, target_cell),
                        used_satellite=False,
                        used_forwarding=used_forwarding,
                        route_type=route_type,
                        send_time=self.sim_time,
                        deliver_time=self.sim_time + total_latency,
                    )
                )
        else:
            # Lookup failed — aircraft not registered anywhere
            # Try satellite fallback
            sat_latency = SATELLITE_UPLINK_S + SATELLITE_PROCESSING_S + SATELLITE_DOWNLINK_S
            sat_latency += self.rng.uniform(0.5, 5.0)  # variable satellite queueing
            self.metrics.record_message(
                MessageMetric(
                    msg_id=f"msg-{len(self.metrics.message_metrics)}",
                    src_icao=src_icao, dst_icao=dst_icao,
                    delivered=True, latency_s=sat_latency,
                    hops=1, used_satellite=True,
                    used_forwarding=False,
                    route_type=route_type,
                    send_time=self.sim_time,
                    deliver_time=self.sim_time + sat_latency,
                )
            )

        # Schedule next message
        self._schedule_next_message(ac)

    def _compute_delivery_latency(self, ac: SimAircraft, target_cell: str) -> float:
        """Compute realistic delivery latency from source to target cell.

        Components:
        - Radio propagation (aircraft → nearest station): distance / c
        - Fiber backhaul between stations: distance / fiber_speed
        - Per-hop processing delay
        - Cell boundary crossing overhead
        - Queueing delay at congested stations
        """
        src_cell = ac.current_cell

        if src_cell == target_cell:
            # Same cell — direct delivery via local station
            stations = self.stations_by_cell.get(src_cell, [])
            if stations:
                nearest = min(stations, key=lambda s: haversine_km(ac.lat, ac.lng, s.lat, s.lng))
                d = haversine_km(ac.lat, ac.lng, nearest.lat, nearest.lng)
                return d / RADIO_PROPAGATION_KM_S + STATION_PROCESSING_DELAY_S
            return STATION_PROCESSING_DELAY_S

        # Multi-cell route
        hops = self._estimate_hops(src_cell, target_cell)
        src_lat, src_lng = h3.cell_to_latlng(src_cell)
        dst_lat, dst_lng = h3.cell_to_latlng(target_cell)
        total_dist = haversine_km(src_lat, src_lng, dst_lat, dst_lng)

        # Radio link: aircraft → nearest ground station
        uplink_delay = 0.0
        src_stations = self.stations_by_cell.get(src_cell, [])
        if src_stations:
            nearest = min(src_stations, key=lambda s: haversine_km(ac.lat, ac.lng, s.lat, s.lng))
            uplink_dist = haversine_km(ac.lat, ac.lng, nearest.lat, nearest.lng)
            uplink_delay = uplink_dist / RADIO_PROPAGATION_KM_S

        # Fiber backhaul between cells
        fiber_delay = total_dist / FIBER_PROPAGATION_KM_S

        # Per-hop processing
        processing = hops * STATION_PROCESSING_DELAY_S

        # Cell boundary crossings
        boundary = max(0, hops - 1) * CELL_HANDOVER_DELAY_S

        # Queueing delay (increases with network load)
        total_queue = sum(
            self.station_queue_depth.get(s.id, 0) / STATION_CAPACITY_MSG_S
            for s in src_stations[:1]
        )

        # Jitter
        jitter = self.rng.uniform(0.001, 0.020)

        return uplink_delay + fiber_delay + processing + boundary + total_queue + jitter

    def _estimate_hops(self, src_cell: str, dst_cell: str) -> int:
        """Estimate hop count between two cells."""
        if src_cell == dst_cell:
            return 0
        try:
            return h3.grid_distance(src_cell, dst_cell)
        except Exception:
            src_lat, src_lng = h3.cell_to_latlng(src_cell)
            dst_lat, dst_lng = h3.cell_to_latlng(dst_cell)
            dist = haversine_km(src_lat, src_lng, dst_lat, dst_lng)
            return max(1, int(dist / 320))  # ~320km per res-2 cell diameter

    # -----------------------------------------------------------------------
    # Spoof detection with realistic parameters
    # -----------------------------------------------------------------------

    def _handle_spoof(self, data: dict) -> None:
        icao = data["icao"]
        ac = self.aircraft.get(icao)
        if ac is None:
            return

        reachable = self._reachable_stations(ac)
        n_stations = len(reachable)

        # Varied spoof offsets — including near-threshold
        offset_weights = [
            ((1.0, 3.0), 0.10),   # subtle — below threshold
            ((3.0, 5.5), 0.20),   # near threshold — boundary cases
            ((5.5, 15.0), 0.35),  # moderate — above threshold
            ((15.0, 50.0), 0.25), # large offset
            ((50.0, 200.0), 0.10), # extreme
        ]
        r = self.rng.random()
        cumulative = 0.0
        low, high = 10.0, 50.0
        for (lo, hi), w in offset_weights:
            cumulative += w
            if r < cumulative:
                low, high = lo, hi
                break

        spoof_offset_km = self.rng.uniform(low, high)
        angle = self.rng.uniform(0, 2 * math.pi)

        # Detection depends on: offset vs threshold, station count, GDOP
        if n_stations >= 3:
            gdop = compute_gdop(ac.lat, ac.lng, reachable)
            mlat_error = mlat_accuracy_m(gdop, n_stations) / 1000.0  # km
            # Effective divergence = spoof_offset - measurement noise
            effective_divergence = spoof_offset_km + self.rng.gauss(0, mlat_error)
            detected = effective_divergence > SPOOF_THRESHOLD_KM
        elif n_stations >= 1:
            # Partial coverage — less reliable detection
            detected = spoof_offset_km > SPOOF_THRESHOLD_KM * 3 and self.rng.random() < 0.5
        else:
            detected = False

        self.metrics.record_spoof_check(
            SpoofMetric(
                icao=icao,
                is_actual_spoof=True,
                detected_as_spoof=detected,
                divergence_km=spoof_offset_km,
                mlat_stations=n_stations,
            )
        )

        # Clean checks with realistic noise
        for _ in range(self.rng.randint(2, 6)):
            if n_stations >= 3:
                gdop = compute_gdop(ac.lat, ac.lng, reachable)
                noise_km = mlat_accuracy_m(gdop, n_stations) / 1000.0
                clean_div = abs(self.rng.gauss(0.5, noise_km * 1.5))
            else:
                clean_div = self.rng.uniform(0.1, 4.0)

            # False positive: clean traffic flagged as spoof
            false_alarm = clean_div > SPOOF_THRESHOLD_KM
            self.metrics.record_spoof_check(
                SpoofMetric(
                    icao=icao,
                    is_actual_spoof=False,
                    detected_as_spoof=false_alarm,
                    divergence_km=clean_div,
                    mlat_stations=n_stations,
                )
            )

        self._schedule(self.rng.uniform(30.0, 180.0), "spoof_attempt", {"icao": icao})

    # -----------------------------------------------------------------------
    # Station failure
    # -----------------------------------------------------------------------

    def _handle_station_failure(self, data: dict) -> None:
        """Remove a fraction of stations to simulate infrastructure failures."""
        n_fail = int(len(self.stations) * self.scenario.station_failure_rate)
        fail_indices = self.rng.sample(range(len(self.stations)), min(n_fail, len(self.stations)))
        for i in fail_indices:
            self.failed_stations.add(self.stations[i].id)
        self._rebuild_station_index()
        logger.info(f"t={self.sim_time:.0f}s: {n_fail} stations failed, "
                     f"{len(self.stations) - len(self.failed_stations)} remaining")

    # -----------------------------------------------------------------------
    # Route classification
    # -----------------------------------------------------------------------

    def _classify_route(self, ac: SimAircraft) -> str:
        """Classify based on actual ground station coverage and geography."""
        reachable = self._reachable_stations(ac)

        if abs(ac.lat) > 60:
            return "polar"

        if len(reachable) == 0:
            if not is_land(ac.lat, ac.lng):
                return "oceanic"
            return "remote"  # on land but no coverage

        if len(reachable) >= 3:
            return "continental"

        return "sparse"  # some coverage but < 3 stations

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _nearest_station(self, ac: SimAircraft) -> str | None:
        reachable = self._reachable_stations(ac)
        if not reachable:
            return None
        return min(
            reachable,
            key=lambda s: haversine_km(ac.lat, ac.lng, s.lat, s.lng),
        ).id

    @staticmethod
    def _bearing(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
        dlng_r = math.radians(lng2 - lng1)
        x = math.sin(dlng_r) * math.cos(lat2_r)
        y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlng_r)
        return (math.degrees(math.atan2(x, y)) + 360) % 360
