# Aero-Mesh

H3-based global mesh network for aircraft ACARS messaging — replacing expensive satellite links with a distributed ground-station + air-to-air mesh.

**Airbus Fly Your Ideas 2026** — Connected Aerospace Security

## Key Features

- **Distributed Addressing** — Rendezvous hashing maps ICAO addresses to home cells. No centralized lookup server.
- **RREQ/RREP Location Discovery** — Two-phase reactive lookup: query home cells, then establish route to aircraft.
- **MLAT Spoof Detection** — Multilateration crosschecks ADS-B self-reported positions. Catches spoofing with 100% TPR, 0% FPR.
- **H3 Geographic Routing** — Yen's K-shortest paths on H3 res-2 cell graph with intra-cell Floyd-Warshall mesh.
- **Seamless Handoffs** — Forwarding pointers maintain connectivity during cell transitions.

## Results

| Metric | Aero-Mesh | Satellite ACARS |
|--------|-----------|-----------------|
| Avg Latency | ~0.06s | ~15s |
| Delivery Rate | 100% | 100% |
| Cost/Message | ~$0 | $3-5 |
| Spoof Detection | Yes (MLAT) | No |

## Quick Start

```bash
pip install -e ".[all]"

# Run evaluation
python eval/run_evaluation.py

# Launch demo notebook
jupyter notebook notebooks/demo.ipynb
```

## Project Structure

```
src/mesh/
├── core/           # Types and configuration
├── addressing/     # Layer 2: Rendezvous location service
├── routing/        # Layer 1: H3 geographic routing
├── positioning/    # MLAT solver, spoof detection, Kalman fusion
├── messaging/      # ACARS message handling and gateway
└── simulation/     # Discrete event simulation and metrics
```

## Architecture

```
┌──────────────────────────────────────────────┐
│  Messaging Layer (gateway.py / acars.py)     │
├──────────────────┬───────────────────────────┤
│  Layer 2         │  Positioning (MLAT)       │
│  Rendezvous      │  TDOA solver              │
│  Addressing      │  ADS-B crosscheck         │
│  RREQ/RREP       │  Kalman fusion            │
├──────────────────┴───────────────────────────┤
│  Layer 1: H3 Geographic Routing              │
│  Inter-cell: Yen's K-shortest paths          │
│  Intra-cell: Floyd-Warshall proactive mesh   │
└──────────────────────────────────────────────┘
```

## Contributors

| Name | GitHub |
|------|--------|
| Po Haoting | [@hoshinoht](https://github.com/hoshinoht) |
| Lucas Lee Jing Yi | [@LLJY](https://github.com/LLJY) |
| Oon Zhen Wei William | [@c0dn](https://github.com/c0dn) |
| Lee Zheng De Janson | |
| Irfan Mohd Yunos Khan | |

*Singapore Institute of Technology*

## Dependencies

- `h3` — Hexagonal grid indexing
- `networkx` — Graph algorithms
- `numpy` / `scipy` — Numerical computation, MLAT solver
- `folium` / `matplotlib` — Visualization
