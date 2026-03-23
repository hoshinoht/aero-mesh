"""TDOA-based multilateration solver for aircraft positioning."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import least_squares

from mesh.core.config import MLAT_MIN_STATIONS, SPEED_OF_LIGHT
from mesh.core.types import GroundStation, MLATFix

# WGS84 ellipsoid constants
_WGS84_A = 6_378_137.0  # semi-major axis (m)
_WGS84_F = 1 / 298.257223563  # flattening
_WGS84_B = _WGS84_A * (1 - _WGS84_F)  # semi-minor axis
_WGS84_E2 = 1 - (_WGS84_B**2 / _WGS84_A**2)  # first eccentricity squared


def lla_to_ecef(lat_deg: float, lng_deg: float, alt_m: float) -> tuple[float, float, float]:
    """Convert geodetic (lat, lng, alt) to ECEF (x, y, z) in meters.

    Parameters
    ----------
    lat_deg : Latitude in degrees.
    lng_deg : Longitude in degrees.
    alt_m   : Altitude above WGS84 ellipsoid in meters.
    """
    lat = math.radians(lat_deg)
    lng = math.radians(lng_deg)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lng = math.sin(lng)
    cos_lng = math.cos(lng)

    # Radius of curvature in the prime vertical
    N = _WGS84_A / math.sqrt(1 - _WGS84_E2 * sin_lat**2)

    x = (N + alt_m) * cos_lat * cos_lng
    y = (N + alt_m) * cos_lat * sin_lng
    z = (N * (1 - _WGS84_E2) + alt_m) * sin_lat

    return (x, y, z)


def ecef_to_lla(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert ECEF (x, y, z) in meters to geodetic (lat_deg, lng_deg, alt_m).

    Uses the iterative Bowring method (converges in ~2-3 iterations).
    """
    lng = math.atan2(y, x)

    # Distance from Z axis
    p = math.sqrt(x**2 + y**2)

    # Initial estimate using spherical approximation
    lat = math.atan2(z, p * (1 - _WGS84_E2))

    for _ in range(10):
        sin_lat = math.sin(lat)
        N = _WGS84_A / math.sqrt(1 - _WGS84_E2 * sin_lat**2)
        lat_new = math.atan2(z + _WGS84_E2 * N * sin_lat, p)
        if abs(lat_new - lat) < 1e-12:
            break
        lat = lat_new

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    N = _WGS84_A / math.sqrt(1 - _WGS84_E2 * sin_lat**2)

    if abs(cos_lat) > 1e-10:
        alt = p / cos_lat - N
    else:
        alt = abs(z) / abs(sin_lat) - N * (1 - _WGS84_E2)

    return (math.degrees(lat), math.degrees(lng), alt)


def compute_tdoa_residuals(
    pos_ecef: np.ndarray,
    station_ecefs: np.ndarray,
    observed_tdoas: np.ndarray,
) -> np.ndarray:
    """Compute TDOA residuals for the current position estimate.

    Parameters
    ----------
    pos_ecef       : Shape (3,) — candidate position in ECEF meters.
    station_ecefs  : Shape (N, 3) — ECEF positions of all N stations.
    observed_tdoas : Shape (N-1,) — observed TDOAs relative to station 0.

    Returns
    -------
    residuals : Shape (N-1,) — difference between observed and predicted TDOAs
                converted to meters (multiplied by c) for numerical stability.
    """
    # Distances from candidate position to each station
    diffs = station_ecefs - pos_ecef  # (N, 3)
    dists = np.linalg.norm(diffs, axis=1)  # (N,)

    # Predicted TDOA: (dist_i - dist_0) / c  for i = 1..N-1
    predicted_tdoas = (dists[1:] - dists[0]) / SPEED_OF_LIGHT

    # Residuals in meters (multiply by c) for better conditioning
    residuals = (observed_tdoas - predicted_tdoas) * SPEED_OF_LIGHT
    return residuals


def solve_mlat(
    stations: list[GroundStation],
    tdoas: list[float],
    initial_guess: tuple[float, float, float] | None = None,
    icao: str = "",
    station_alt_m: float = 0.0,
) -> MLATFix:
    """Solve for aircraft position using TDOA multilateration.

    Parameters
    ----------
    stations      : List of GroundStation objects (>= MLAT_MIN_STATIONS).
    tdoas         : Time differences of arrival relative to station[0].
                    Length must equal len(stations) - 1.
    initial_guess : Optional (lat_deg, lng_deg, alt_m) starting point.
                    If None, the centroid of stations at 10 km altitude is used.
    icao          : Aircraft ICAO identifier for the returned MLATFix.
    station_alt_m : Assumed altitude (m) for ground stations (GroundStation has
                    no alt field, so this default is applied uniformly).

    Returns
    -------
    MLATFix with the solved position, residual error, and station metadata.

    Raises
    ------
    ValueError : If fewer than MLAT_MIN_STATIONS are provided or tdoas length
                 does not match.
    """
    n = len(stations)
    if n < MLAT_MIN_STATIONS:
        raise ValueError(
            f"Need at least {MLAT_MIN_STATIONS} stations, got {n}"
        )
    if len(tdoas) != n - 1:
        raise ValueError(
            f"Expected {n - 1} TDOAs for {n} stations, got {len(tdoas)}"
        )

    # Convert stations to ECEF
    station_ecefs = np.array(
        [lla_to_ecef(s.lat, s.lng, station_alt_m) for s in stations]
    )
    observed_tdoas = np.asarray(tdoas, dtype=np.float64)

    # Initial guess
    if initial_guess is not None:
        x0 = np.array(lla_to_ecef(*initial_guess))
    else:
        # Centroid of stations at 10 000 m altitude
        mean_lat = sum(s.lat for s in stations) / n
        mean_lng = sum(s.lng for s in stations) / n
        x0 = np.array(lla_to_ecef(mean_lat, mean_lng, 10_000.0))

    # Solve via least squares
    result = least_squares(
        fun=compute_tdoa_residuals,
        x0=x0,
        args=(station_ecefs, observed_tdoas),
        method="lm",  # Levenberg-Marquardt
    )

    # Convert solution back to LLA
    lat, lng, alt = ecef_to_lla(*result.x)

    # Residual error: RMS of residuals (which are in meters)
    residual_error = float(np.sqrt(np.mean(result.fun**2)))

    return MLATFix(
        icao=icao,
        lat=lat,
        lng=lng,
        alt_m=alt,
        timestamp=time.time(),
        num_stations=n,
        residual_error=residual_error,
        station_ids=[s.id for s in stations],
    )
