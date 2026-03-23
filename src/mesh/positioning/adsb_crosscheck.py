"""ADS-B spoof detection by cross-checking against MLAT positions."""

from __future__ import annotations

import math

from mesh.core.config import SPOOF_THRESHOLD_KM
from mesh.core.types import MLATFix, SpoofCheckResult, SpoofStatus


def haversine_distance(
    lat1: float, lng1: float, lat2: float, lng2: float
) -> float:
    """Great-circle distance between two points in kilometers.

    Parameters are in degrees.
    """
    R = 6_371.0  # mean Earth radius in km

    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlng / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c


def check_spoof(
    mlat_fix: MLATFix,
    adsb_lat: float,
    adsb_lng: float,
    adsb_alt: float,
    threshold_km: float = SPOOF_THRESHOLD_KM,
) -> SpoofCheckResult:
    """Compare an MLAT-derived position with ADS-B self-reported position.

    Parameters
    ----------
    mlat_fix     : Position fix from multilateration.
    adsb_lat     : ADS-B reported latitude (degrees).
    adsb_lng     : ADS-B reported longitude (degrees).
    adsb_alt     : ADS-B reported altitude (meters).
    threshold_km : Distance (km) above which the position is deemed spoofed.

    Returns
    -------
    SpoofCheckResult with status, divergence, and confidence score.
    """
    # Horizontal divergence
    horiz_km = haversine_distance(mlat_fix.lat, mlat_fix.lng, adsb_lat, adsb_lng)

    # Vertical divergence converted to km
    vert_km = abs(mlat_fix.alt_m - adsb_alt) / 1000.0

    # Total 3-D divergence
    divergence_km = math.sqrt(horiz_km**2 + vert_km**2)

    # Classify
    if divergence_km > threshold_km:
        status = SpoofStatus.SPOOFED
    elif divergence_km > threshold_km / 2:
        status = SpoofStatus.SUSPECT
    else:
        status = SpoofStatus.CLEAN

    # Confidence: higher when more stations contribute and residual is low.
    # Residual penalty: a 1 000 m residual drives confidence toward 0.
    residual_factor = max(0.0, 1.0 - mlat_fix.residual_error / 1000.0)
    # Station bonus: more stations -> higher confidence (diminishing returns)
    station_factor = min(1.0, mlat_fix.num_stations / 6.0)
    confidence = round(residual_factor * station_factor, 4)
    confidence = max(0.0, min(1.0, confidence))

    return SpoofCheckResult(
        icao=mlat_fix.icao,
        status=status,
        divergence_km=round(divergence_km, 6),
        mlat_position=(mlat_fix.lat, mlat_fix.lng, mlat_fix.alt_m),
        adsb_position=(adsb_lat, adsb_lng, adsb_alt),
        confidence=confidence,
    )
