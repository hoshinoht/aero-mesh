"""Kalman filter fusing MLAT partial fixes with ADS-B data."""

from __future__ import annotations

import numpy as np

from mesh.core.types import MLATFix


class PositionFusionFilter:
    """6-state Kalman filter for aircraft position and velocity.

    State vector: [lat, lng, alt, v_lat, v_lng, v_alt]
      - lat, lng in degrees
      - alt in meters
      - v_lat, v_lng in degrees/second
      - v_alt in meters/second

    All covariances use the same unit basis as the state vector.
    """

    _STATE_DIM = 6
    _POS_DIM = 3

    def __init__(
        self,
        initial_lat: float,
        initial_lng: float,
        initial_alt: float,
    ) -> None:
        # State vector
        self._x = np.array(
            [initial_lat, initial_lng, initial_alt, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )

        # Covariance — moderately large initial uncertainty
        self._P = np.diag([
            1.0,     # lat (deg^2)  ~111 km
            1.0,     # lng (deg^2)
            1e6,     # alt (m^2)    ~1000 m
            0.01,    # v_lat
            0.01,    # v_lng
            100.0,   # v_alt
        ])

        # Process noise (tuned for typical en-route maneuvering)
        self._Q = np.diag([
            1e-8,    # lat
            1e-8,    # lng
            1.0,     # alt
            1e-10,   # v_lat
            1e-10,   # v_lng
            0.01,    # v_alt
        ])

        # Observation matrix: we observe position only (lat, lng, alt)
        self._H = np.zeros((self._POS_DIM, self._STATE_DIM))
        self._H[0, 0] = 1.0  # lat
        self._H[1, 1] = 1.0  # lng
        self._H[2, 2] = 1.0  # alt

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> tuple[float, float, float]:
        """Current estimated position (lat_deg, lng_deg, alt_m)."""
        return (float(self._x[0]), float(self._x[1]), float(self._x[2]))

    @property
    def velocity(self) -> tuple[float, float, float]:
        """Current estimated velocity (v_lat, v_lng, v_alt)."""
        return (float(self._x[3]), float(self._x[4]), float(self._x[5]))

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, dt: float) -> None:
        """Constant-velocity prediction step.

        Parameters
        ----------
        dt : Time step in seconds since the last predict/update.
        """
        # State transition matrix (constant velocity)
        F = np.eye(self._STATE_DIM)
        F[0, 3] = dt  # lat += v_lat * dt
        F[1, 4] = dt  # lng += v_lng * dt
        F[2, 5] = dt  # alt += v_alt * dt

        # Scale process noise by dt
        Q_scaled = self._Q * dt

        self._x = F @ self._x
        self._P = F @ self._P @ F.T + Q_scaled

    # ------------------------------------------------------------------
    # Update helpers
    # ------------------------------------------------------------------

    def _update(self, z: np.ndarray, R: np.ndarray) -> None:
        """Generic Kalman measurement update.

        Parameters
        ----------
        z : Measurement vector (3,) — [lat, lng, alt].
        R : Measurement noise covariance (3, 3).
        """
        H = self._H
        y = z - H @ self._x                          # innovation
        S = H @ self._P @ H.T + R                    # innovation covariance
        K = self._P @ H.T @ np.linalg.inv(S)         # Kalman gain

        self._x = self._x + K @ y
        I = np.eye(self._STATE_DIM)
        # Joseph form for numerical stability
        IKH = I - K @ H
        self._P = IKH @ self._P @ IKH.T + K @ R @ K.T

    # ------------------------------------------------------------------
    # Measurement updates
    # ------------------------------------------------------------------

    def update_mlat(self, mlat_fix: MLATFix) -> None:
        """Incorporate an MLAT position fix.

        Measurement noise is derived from the fix's residual error and station
        count.  More stations and lower residuals yield tighter noise.
        """
        # Convert residual (meters) to approximate degree uncertainty
        # 1 degree latitude ~ 111 320 m
        deg_per_m = 1.0 / 111_320.0
        pos_sigma_deg = mlat_fix.residual_error * deg_per_m

        # Fewer stations -> inflate uncertainty
        station_factor = max(1.0, 6.0 / max(mlat_fix.num_stations, 1))

        lat_var = (pos_sigma_deg * station_factor) ** 2
        lng_var = (pos_sigma_deg * station_factor) ** 2
        alt_var = (mlat_fix.residual_error * station_factor) ** 2

        R = np.diag([lat_var, lng_var, alt_var])
        z = np.array([mlat_fix.lat, mlat_fix.lng, mlat_fix.alt_m])

        self._update(z, R)

    def update_adsb(
        self,
        lat: float,
        lng: float,
        alt: float,
        accuracy_m: float = 500.0,
    ) -> None:
        """Incorporate an ADS-B position report.

        Parameters
        ----------
        lat        : Reported latitude (degrees).
        lng        : Reported longitude (degrees).
        alt        : Reported altitude (meters).
        accuracy_m : Reported or assumed position accuracy in meters.
        """
        deg_per_m = 1.0 / 111_320.0
        pos_sigma_deg = accuracy_m * deg_per_m

        R = np.diag([
            pos_sigma_deg**2,
            pos_sigma_deg**2,
            accuracy_m**2,
        ])
        z = np.array([lat, lng, alt])

        self._update(z, R)
