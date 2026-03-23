"""Configuration parameters for the aero-mesh network."""

# H3 resolutions
H3_RES_INTER = 2  # ~300 km diameter per cell, ~5882 cells globally
H3_RES_INTRA = 5  # ~5 km cells for intra-cell mesh

# Addressing
K_HOME_CELLS = 6  # number of home cells per ICAO
BINDING_TTL = 1800  # seconds (30 min)
FORWARDING_TTL = 300  # seconds (5 min)

# Routing
K_ROUTES = 3  # Yen's K for route redundancy
ROUTE_CACHE_TTL = 300  # seconds (5 min)

# Edge weight parameters
WEIGHT_ALPHA = 1.0  # distance
WEIGHT_BETA = 10.0  # coverage (ground station density)
WEIGHT_GAMMA = 50.0  # relay penalty (air-to-air)
WEIGHT_DELTA = 5.0  # congestion

# Positioning
MLAT_MIN_STATIONS = 3
SPOOF_THRESHOLD_KM = 5.0
SPEED_OF_LIGHT = 299_792_458.0  # m/s

# Air-to-air relay
AIRCRAFT_RADIO_HORIZON_KM = 740.0  # at FL350

# Satellite fallback
SATELLITE_LATENCY_S = 15.0  # typical satellite ACARS latency
SATELLITE_COST_PER_MSG = 3.50  # USD estimate

# Simulation
SIM_GROUND_PROPAGATION_SPEED_KM_S = 200.0  # effective speed over ground network
SIM_AIR_PROPAGATION_SPEED_KM_S = 100.0  # effective speed over air relay
SIM_PROCESSING_DELAY_S = 0.01  # per-hop processing delay
