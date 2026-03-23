"""Scenario generation — realistic aircraft trajectories and ground station placement.

Uses polygon-based continent boundaries for land/ocean classification,
models flight phases (climb/cruise/descent), and supports diverse route
types including polar, transoceanic, and high-density scenarios.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import h3

from mesh.core.types import Aircraft, GroundStation
from mesh.core.config import H3_RES_INTER, H3_RES_INTRA


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Waypoint:
    """A waypoint with full flight state."""

    lat: float
    lng: float
    alt_ft: float  # altitude in feet
    speed_kts: float  # ground speed in knots
    phase: str  # "climb", "cruise", "descent", "ground"
    elapsed_s: float = 0.0  # seconds since departure


@dataclass
class FlightRoute:
    """A flight route with full waypoint state."""

    name: str
    src_icao_airport: str
    dst_icao_airport: str
    waypoints: list[tuple[float, float]]  # (lat, lng) for backward compat
    full_waypoints: list[Waypoint] = field(default_factory=list)
    cruise_alt_ft: float = 35000.0
    cruise_speed_kts: float = 480.0
    distance_nm: float = 0.0  # total route distance in nautical miles


@dataclass
class Scenario:
    """A complete simulation scenario."""

    name: str
    ground_stations: list[GroundStation]
    flights: list[FlightRoute]
    spoof_targets: list[str] = field(default_factory=list)
    duration_s: float = 3600.0 * 6
    station_failure_rate: float = 0.0  # fraction of stations that fail mid-sim
    station_failure_time_s: float = 0.0  # when failures start


# ---------------------------------------------------------------------------
# Airports
# ---------------------------------------------------------------------------

AIRPORTS = {
    "SIN": (1.3644, 103.9915),
    "SYD": (-33.9461, 151.1772),
    "LHR": (51.4700, -0.4543),
    "JFK": (40.6413, -73.7781),
    "LAX": (33.9425, -118.4081),
    "DXB": (25.2532, 55.3657),
    "HND": (35.5494, 139.7798),
    "CDG": (49.0097, 2.5479),
    "FRA": (50.0379, 8.5622),
    "HKG": (22.3080, 113.9185),
    "DEL": (28.5562, 77.1000),
    "GRU": (-23.4356, -46.4731),
    "JNB": (-26.1392, 28.2460),
    "ANC": (61.1743, -149.9982),
    "NRT": (35.7720, 140.3929),   # Tokyo Narita
    "ICN": (37.4602, 126.4407),   # Seoul Incheon
    "DOH": (25.2731, 51.6082),    # Doha
    "IST": (41.2753, 28.7519),    # Istanbul
    "MEX": (19.4361, -99.0719),   # Mexico City
    "EZE": (-34.8222, -58.5358),  # Buenos Aires
    "CPT": (-33.9649, 18.6017),   # Cape Town
    "PEK": (40.0799, 116.6031),   # Beijing
    "BKK": (13.6900, 100.7501),   # Bangkok
    "KUL": (2.7456, 101.7099),    # Kuala Lumpur
}

# ---------------------------------------------------------------------------
# Land/ocean classification using simplified continent bounding polygons
# ---------------------------------------------------------------------------

# Each continent is a list of (lat, lng) vertices forming a rough polygon.
# Point-in-polygon test determines if a coordinate is on land.
_CONTINENT_POLYGONS = {
    "north_america": [
        (72, -168), (72, -55), (48, -52), (25, -80), (15, -85),
        (7, -77), (15, -105), (32, -118), (48, -125), (55, -132),
        (60, -140), (65, -168),
    ],
    "south_america": [
        (12, -80), (7, -77), (-5, -35), (-15, -40), (-35, -55),
        (-55, -68), (-55, -75), (-18, -80), (0, -80),
    ],
    "europe": [
        (36, -10), (38, 0), (43, 5), (48, -5), (55, -10),
        (62, -10), (71, 28), (70, 40), (55, 40), (45, 40),
        (38, 28), (35, 25), (36, 10),
    ],
    "africa": [
        (37, -17), (35, 10), (30, 32), (12, 44), (2, 42),
        (-12, 50), (-26, 33), (-35, 18), (-35, 15), (-5, 12),
        (5, -5), (15, -17),
    ],
    "asia": [
        (70, 40), (70, 180), (50, 140), (35, 140), (22, 120),
        (10, 105), (0, 100), (5, 80), (8, 77), (25, 68),
        (30, 48), (38, 28), (45, 40), (55, 40),
    ],
    "oceania": [
        (-10, 112), (-10, 155), (-20, 155), (-45, 170), (-45, 112),
        (-30, 115),
    ],
    "central_america": [
        (25, -90), (15, -85), (7, -77), (7, -83), (15, -92),
    ],
    "indonesia_malaysia": [
        (7, 95), (7, 120), (-8, 140), (-11, 115), (-8, 105), (0, 95),
    ],
    "japan_korea": [
        (30, 128), (40, 128), (46, 145), (44, 146), (30, 130),
    ],
    "uk_ireland": [
        (50, -11), (59, -11), (59, 2), (50, 2),
    ],
    "iceland": [
        (63, -25), (66.5, -25), (66.5, -13), (63, -13),
    ],
    "india_subcontinent": [
        (35, 68), (35, 90), (28, 97), (22, 90), (8, 77), (8, 72),
        (20, 68),
    ],
    "middle_east": [
        (38, 28), (38, 60), (25, 60), (12, 44), (25, 32),
        (30, 32), (35, 25),
    ],
    "greenland": [
        (60, -55), (60, -43), (70, -20), (84, -20), (84, -75), (72, -58),
    ],
    "new_zealand": [
        (-34, 172), (-47, 166), (-47, 179), (-34, 179),
    ],
}

# Water bodies INSIDE continent polygons that should be excluded
_WATER_EXCLUSION_ZONES = [
    # Hudson Bay
    [(51, -95), (51, -78), (58, -78), (63, -82), (63, -95)],
    # James Bay (southern extension of Hudson Bay)
    [(50, -82), (50, -78), (55, -78), (55, -82)],
    # Great Lakes (simplified)
    [(41, -92), (41, -76), (49, -76), (49, -92)],
    # Gulf of St. Lawrence
    [(46, -67), (46, -56), (52, -56), (52, -60), (49, -67)],
    # Labrador Sea / Davis Strait
    [(55, -65), (55, -48), (66, -48), (66, -56), (60, -65)],
    # Gulf of Bothnia (between Sweden and Finland)
    [(60, 17), (60, 26), (66, 26), (66, 17)],
    # Mediterranean Sea
    [(30, -5), (30, 37), (47, 37), (47, 5), (43, 5), (38, -5)],
    # Black Sea
    [(41, 27), (41, 42), (47, 42), (47, 27)],
    # Caspian Sea
    [(37, 47), (37, 54), (47, 54), (47, 47)],
    # Red Sea
    [(12, 36), (12, 44), (30, 44), (30, 32), (22, 36)],
    # Persian Gulf (stop before UAE coast at 54E)
    [(24, 48), (24, 54), (30, 54), (30, 48)],
    # Sea of Japan (stop before Japanese coast at ~135E)
    [(33, 128), (33, 135), (52, 135), (52, 128)],
    # Bay of Bengal (partial, stay east of Indian coast)
    [(5, 82), (5, 93), (18, 93), (18, 82)],
    # Gulf of Mexico
    [(18, -98), (18, -82), (30, -82), (30, -98)],
    # Caribbean Sea
    [(8, -85), (8, -60), (20, -60), (20, -85)],
    # North Sea (east of 1E to avoid UK coast)
    [(52, 1), (52, 9), (62, 9), (62, 1)],
]


def _point_in_polygon(lat: float, lng: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        if ((yi > lat) != (yj > lat)) and (lng < (xj - xi) * (lat - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def is_land(lat: float, lng: float) -> bool:
    """Determine if a coordinate is on land using continent polygons minus water exclusions."""
    # First check if inside any continent polygon
    on_continent = False
    for polygon in _CONTINENT_POLYGONS.values():
        if _point_in_polygon(lat, lng, polygon):
            on_continent = True
            break

    if not on_continent:
        return False

    # Then check if inside a water exclusion zone
    for water_zone in _WATER_EXCLUSION_ZONES:
        if _point_in_polygon(lat, lng, water_zone):
            return False

    return True


# ---------------------------------------------------------------------------
# Great circle and haversine
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Haversine distance in km."""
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


def haversine_nm(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Haversine distance in nautical miles."""
    return haversine_km(lat1, lng1, lat2, lng2) / 1.852


def initial_bearing(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Initial bearing in degrees from point 1 to point 2."""
    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    dlng_r = math.radians(lng2 - lng1)
    x = math.sin(dlng_r) * math.cos(lat2_r)
    y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlng_r)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def great_circle_waypoints(
    lat1: float, lng1: float, lat2: float, lng2: float, n_points: int = 50
) -> list[tuple[float, float]]:
    """Generate waypoints along a great circle path."""
    lat1_r, lng1_r = math.radians(lat1), math.radians(lng1)
    lat2_r, lng2_r = math.radians(lat2), math.radians(lng2)

    d = 2 * math.asin(
        math.sqrt(
            math.sin((lat2_r - lat1_r) / 2) ** 2
            + math.cos(lat1_r) * math.cos(lat2_r) * math.sin((lng2_r - lng1_r) / 2) ** 2
        )
    )

    waypoints = []
    for i in range(n_points + 1):
        f = i / n_points
        if d < 1e-10:
            waypoints.append((lat1, lng1))
            continue
        a = math.sin((1 - f) * d) / math.sin(d)
        b = math.sin(f * d) / math.sin(d)
        x = a * math.cos(lat1_r) * math.cos(lng1_r) + b * math.cos(lat2_r) * math.cos(lng2_r)
        y = a * math.cos(lat1_r) * math.sin(lng1_r) + b * math.cos(lat2_r) * math.sin(lng2_r)
        z = a * math.sin(lat1_r) + b * math.sin(lat2_r)
        lat = math.degrees(math.atan2(z, math.sqrt(x ** 2 + y ** 2)))
        lng = math.degrees(math.atan2(y, x))
        waypoints.append((lat, lng))
    return waypoints


# ---------------------------------------------------------------------------
# Flight phase modeling
# ---------------------------------------------------------------------------

def _build_flight_profile(
    waypoints: list[tuple[float, float]],
    cruise_alt_ft: float = 35000.0,
    cruise_speed_kts: float = 480.0,
    climb_rate_fpm: float = 2500.0,
    descent_rate_fpm: float = 1800.0,
    climb_speed_kts: float = 310.0,
    descent_speed_kts: float = 280.0,
    ground_speed_kts: float = 20.0,
) -> list[Waypoint]:
    """Build a realistic altitude/speed profile for a flight.

    Phases: ground → climb → cruise → descent → ground
    Climb from 0 to cruise_alt. Descent from cruise_alt to 0.
    """
    n = len(waypoints)
    if n < 3:
        return [Waypoint(lat, lng, 0, 0, "ground") for lat, lng in waypoints]

    # Compute total route distance
    total_nm = 0.0
    cumulative_nm = [0.0]
    for i in range(1, n):
        d = haversine_nm(waypoints[i - 1][0], waypoints[i - 1][1],
                         waypoints[i][0], waypoints[i][1])
        total_nm += d
        cumulative_nm.append(total_nm)

    # Climb takes: cruise_alt_ft / climb_rate_fpm minutes
    climb_time_min = cruise_alt_ft / climb_rate_fpm
    climb_dist_nm = climb_speed_kts * (climb_time_min / 60.0)

    descent_time_min = cruise_alt_ft / descent_rate_fpm
    descent_dist_nm = descent_speed_kts * (descent_time_min / 60.0)

    # Build profile
    profile = []
    elapsed = 0.0
    for i, (lat, lng) in enumerate(waypoints):
        dist = cumulative_nm[i]
        dist_from_end = total_nm - dist

        if dist < 5:
            # Taxi/takeoff
            phase = "ground"
            alt = 0.0
            speed = ground_speed_kts
        elif dist < climb_dist_nm + 5:
            # Climbing
            phase = "climb"
            climb_frac = min(1.0, (dist - 5) / max(climb_dist_nm, 1))
            alt = cruise_alt_ft * climb_frac
            speed = climb_speed_kts + (cruise_speed_kts - climb_speed_kts) * climb_frac
        elif dist_from_end < 5:
            # Landing
            phase = "ground"
            alt = 0.0
            speed = ground_speed_kts
        elif dist_from_end < descent_dist_nm + 5:
            # Descending
            phase = "descent"
            descent_frac = min(1.0, (dist_from_end - 5) / max(descent_dist_nm, 1))
            alt = cruise_alt_ft * descent_frac
            speed = descent_speed_kts + (cruise_speed_kts - descent_speed_kts) * descent_frac
        else:
            # Cruising
            phase = "cruise"
            alt = cruise_alt_ft
            speed = cruise_speed_kts

        if i > 0 and speed > 0:
            seg_nm = cumulative_nm[i] - cumulative_nm[i - 1]
            prev_speed = profile[-1].speed_kts if profile else speed
            avg_speed = (speed + prev_speed) / 2
            elapsed += (seg_nm / max(avg_speed, 1)) * 3600.0  # seconds

        profile.append(Waypoint(lat, lng, alt, speed, phase, elapsed))

    return profile


# ---------------------------------------------------------------------------
# Ground station placement
# ---------------------------------------------------------------------------

def radio_horizon_km(alt_ft: float) -> float:
    """Radio line-of-sight distance in km for given altitude.

    d = 3.57 * sqrt(h_meters) for ground-to-air.
    """
    h_m = alt_ft * 0.3048
    return 3.57 * math.sqrt(max(h_m, 0))


def station_range_km(station_alt_m: float = 30.0, aircraft_alt_ft: float = 35000.0) -> float:
    """Max comm range between a station and aircraft in km.

    Combined radio horizon of station + aircraft.
    """
    d_station = 3.57 * math.sqrt(station_alt_m)
    d_aircraft = 3.57 * math.sqrt(aircraft_alt_ft * 0.3048)
    return d_station + d_aircraft


def place_ground_stations_along_route(
    route: FlightRoute,
    rng: random.Random | None = None,
    station_id_offset: int = 0,
) -> list[GroundStation]:
    """Place ground stations along a flight route, only on land.

    Uses polygon-based land detection. Places 3-5 stations per
    land-based res-2 cell to enable MLAT with geometric diversity.
    """
    if rng is None:
        rng = random.Random()

    stations = []
    placed_cells: set[str] = set()
    station_id = station_id_offset

    for lat, lng in route.waypoints:
        if not is_land(lat, lng):
            continue

        cell_res2 = h3.latlng_to_cell(lat, lng, H3_RES_INTER)
        if cell_res2 in placed_cells:
            continue
        placed_cells.add(cell_res2)

        # Place 3-5 stations with geographic spread for GDOP
        n_stations = rng.randint(3, 5)
        for j in range(n_stations):
            # Distribute stations around the cell center with ~50-150km spread
            angle = (2 * math.pi * j / n_stations) + rng.uniform(-0.3, 0.3)
            radius_deg = rng.uniform(0.3, 1.2)  # ~33-133 km
            slat = lat + radius_deg * math.cos(angle)
            slng = lng + radius_deg * math.sin(angle) / max(math.cos(math.radians(lat)), 0.1)

            # Ensure station is on land — try progressively closer offsets
            if not is_land(slat, slng):
                placed = False
                for shrink in [0.3, 0.1, 0.0]:
                    slat = lat + radius_deg * shrink * math.cos(angle)
                    slng = lng + radius_deg * shrink * math.sin(angle) / max(math.cos(math.radians(lat)), 0.1)
                    if is_land(slat, slng):
                        placed = True
                        break
                if not placed:
                    # Place directly at the waypoint (known to be on land)
                    slat = lat + rng.uniform(-0.05, 0.05)
                    slng = lng + rng.uniform(-0.05, 0.05)

            cell_res5 = h3.latlng_to_cell(slat, slng, H3_RES_INTRA)
            stations.append(
                GroundStation(
                    id=f"GS-{station_id:04d}",
                    lat=slat,
                    lng=slng,
                    cell_res2=h3.latlng_to_cell(slat, slng, H3_RES_INTER),
                    cell_res5=cell_res5,
                    public_key=f"key-{station_id}".encode(),
                )
            )
            station_id += 1

    return stations


# ---------------------------------------------------------------------------
# Flight creation
# ---------------------------------------------------------------------------

def create_flight(
    name: str,
    src: str,
    dst: str,
    icao: str | None = None,
    n_waypoints: int = 50,
    cruise_alt_ft: float = 35000.0,
    cruise_speed_kts: float = 480.0,
) -> FlightRoute:
    """Create a flight route with full phase profile."""
    src_pos = AIRPORTS[src]
    dst_pos = AIRPORTS[dst]
    waypoints = great_circle_waypoints(*src_pos, *dst_pos, n_waypoints)
    profile = _build_flight_profile(waypoints, cruise_alt_ft, cruise_speed_kts)
    dist_nm = haversine_nm(*src_pos, *dst_pos)

    return FlightRoute(
        name=name,
        src_icao_airport=src,
        dst_icao_airport=dst,
        waypoints=waypoints,
        full_waypoints=profile,
        cruise_alt_ft=cruise_alt_ft,
        cruise_speed_kts=cruise_speed_kts,
        distance_nm=dist_nm,
    )


def generate_random_icao() -> str:
    """Generate a random 6-char hex ICAO address."""
    return f"{random.randint(0, 0xFFFFFF):06X}"


# ---------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------

def build_continental_scenario(seed: int = 42) -> Scenario:
    """SIN→SYD route — mostly coastal/land with partial ocean crossings."""
    rng = random.Random(seed)
    route = create_flight("SIN-SYD", "SIN", "SYD", n_waypoints=80)
    stations = place_ground_stations_along_route(route, rng)
    return Scenario(
        name="continental_sin_syd",
        ground_stations=stations,
        flights=[route],
        duration_s=route.full_waypoints[-1].elapsed_s * 1.1 if route.full_waypoints else 3600 * 8,
    )


def build_oceanic_scenario(seed: int = 43) -> Scenario:
    """LHR→JFK — North Atlantic crossing, significant ocean gap."""
    rng = random.Random(seed)
    route = create_flight("LHR-JFK", "LHR", "JFK", n_waypoints=80)
    stations = place_ground_stations_along_route(route, rng)
    return Scenario(
        name="oceanic_lhr_jfk",
        ground_stations=stations,
        flights=[route],
        duration_s=route.full_waypoints[-1].elapsed_s * 1.1 if route.full_waypoints else 3600 * 8,
    )


def build_transpacific_scenario(seed: int = 44) -> Scenario:
    """SYD→LAX — transpacific, massive mid-ocean gap with zero ground stations."""
    rng = random.Random(seed)
    route = create_flight("SYD-LAX", "SYD", "LAX", n_waypoints=100)
    stations = place_ground_stations_along_route(route, rng)
    return Scenario(
        name="transpacific_syd_lax",
        ground_stations=stations,
        flights=[route],
        duration_s=route.full_waypoints[-1].elapsed_s * 1.1 if route.full_waypoints else 3600 * 14,
    )


def build_polar_scenario(seed: int = 45) -> Scenario:
    """LAX→FRA — great circle over Arctic, sparse polar coverage."""
    rng = random.Random(seed)
    route = create_flight("LAX-FRA", "LAX", "FRA", n_waypoints=80)
    stations = place_ground_stations_along_route(route, rng)
    return Scenario(
        name="polar_lax_fra",
        ground_stations=stations,
        flights=[route],
        duration_s=route.full_waypoints[-1].elapsed_s * 1.1 if route.full_waypoints else 3600 * 11,
    )


def build_spoof_scenario(seed: int = 46) -> Scenario:
    """DXB→SIN with multiple spoofing attempts at varied offsets."""
    rng = random.Random(seed)
    route = create_flight("DXB-SIN", "DXB", "SIN", n_waypoints=60)
    stations = place_ground_stations_along_route(route, rng)
    spoof_icaos = [generate_random_icao() for _ in range(5)]
    return Scenario(
        name="spoof_dxb_sin",
        ground_stations=stations,
        flights=[route],
        spoof_targets=spoof_icaos,
        duration_s=route.full_waypoints[-1].elapsed_s * 1.1 if route.full_waypoints else 3600 * 7,
    )


def build_station_failure_scenario(seed: int = 47) -> Scenario:
    """SIN→HND with 40% station failures at the 30-minute mark."""
    rng = random.Random(seed)
    route = create_flight("SIN-HND", "SIN", "HND", n_waypoints=60)
    stations = place_ground_stations_along_route(route, rng)
    return Scenario(
        name="station_failure_sin_hnd",
        ground_stations=stations,
        flights=[route],
        station_failure_rate=0.4,
        station_failure_time_s=1800.0,
        duration_s=route.full_waypoints[-1].elapsed_s * 1.1 if route.full_waypoints else 3600 * 6,
    )


def build_high_density_scenario(seed: int = 48) -> Scenario:
    """10 simultaneous flights into European hub airports."""
    rng = random.Random(seed)
    routes_spec = [
        ("LHR-CDG", "LHR", "CDG"), ("FRA-LHR", "FRA", "LHR"),
        ("CDG-FRA", "CDG", "FRA"), ("DXB-LHR", "DXB", "LHR"),
        ("HKG-LHR", "HKG", "LHR"), ("DEL-CDG", "DEL", "CDG"),
        ("JFK-LHR", "JFK", "LHR"), ("SIN-LHR", "SIN", "LHR"),
        ("GRU-CDG", "GRU", "CDG"), ("ICN-FRA", "ICN", "FRA"),
    ]
    flights = [create_flight(n, s, d, n_waypoints=60) for n, s, d in routes_spec]
    all_stations = []
    sid = 0
    for f in flights:
        new = place_ground_stations_along_route(f, rng, station_id_offset=sid)
        all_stations.extend(new)
        sid += len(new)
    # Deduplicate by res-5 cell
    seen = set()
    deduped = []
    for s in all_stations:
        if s.cell_res5 not in seen:
            seen.add(s.cell_res5)
            deduped.append(s)
    max_dur = max((f.full_waypoints[-1].elapsed_s for f in flights if f.full_waypoints), default=3600 * 12)
    return Scenario(
        name="high_density_europe",
        ground_stations=deduped,
        flights=flights,
        duration_s=max_dur * 1.1,
    )


def build_multi_route_scenario(seed: int = 49) -> Scenario:
    """4 diverse simultaneous flights for general evaluation."""
    rng = random.Random(seed)
    routes_spec = [
        ("SIN-SYD", "SIN", "SYD"),
        ("LHR-JFK", "LHR", "JFK"),
        ("DXB-HND", "DXB", "HND"),
        ("LAX-FRA", "LAX", "FRA"),
    ]
    flights = [create_flight(n, s, d, n_waypoints=70) for n, s, d in routes_spec]
    all_stations = []
    sid = 0
    for f in flights:
        new = place_ground_stations_along_route(f, rng, station_id_offset=sid)
        all_stations.extend(new)
        sid += len(new)
    max_dur = max((f.full_waypoints[-1].elapsed_s for f in flights if f.full_waypoints), default=3600 * 12)
    return Scenario(
        name="multi_route",
        ground_stations=all_stations,
        flights=flights,
        duration_s=max_dur * 1.1,
    )
