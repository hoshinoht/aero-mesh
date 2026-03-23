"""Evaluate the rendezvous hashing algorithm.

Measures:
1. Geographic distribution of home cells
2. Load balance across cells
3. Lookup distance (distance to nearest home cell)
4. Consistency under cell removal
5. Comparison vs consistent hashing and random assignment
6. Computation overhead
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import h3

from mesh.addressing.rendezvous import home_cells, _all_res2_cells, _rendezvous_weight
from mesh.core.config import K_HOME_CELLS


def haversine_km(lat1, lng1, lat2, lng2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlng / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ---------------------------------------------------------------------------
# 1. Geographic distribution
# ---------------------------------------------------------------------------

def eval_geographic_distribution(n_icaos: int = 1000, k: int = K_HOME_CELLS) -> dict:
    """Measure how well home cells are spread geographically."""
    rng = random.Random(42)
    icaos = [f"{rng.randint(0, 0xFFFFFF):06X}" for _ in range(n_icaos)]

    min_spreads = []
    avg_spreads = []
    continent_counts = []

    for icao in icaos:
        cells = home_cells(icao, k)
        centers = [h3.cell_to_latlng(c) for c in cells]

        # Pairwise distances between home cells
        dists = []
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                d = haversine_km(centers[i][0], centers[i][1], centers[j][0], centers[j][1])
                dists.append(d)

        min_spreads.append(min(dists) if dists else 0)
        avg_spreads.append(sum(dists) / len(dists) if dists else 0)

        # Count distinct hemispheres/quadrants
        n_hemispheres = len(set((lat > 0, lng > 0) for lat, lng in centers))
        continent_counts.append(n_hemispheres)

    return {
        "n_icaos": n_icaos,
        "k": k,
        "min_spread_km": {
            "mean": sum(min_spreads) / len(min_spreads),
            "min": min(min_spreads),
            "max": max(min_spreads),
            "p10": sorted(min_spreads)[len(min_spreads) // 10],
        },
        "avg_spread_km": {
            "mean": sum(avg_spreads) / len(avg_spreads),
            "min": min(avg_spreads),
            "max": max(avg_spreads),
        },
        "quadrant_coverage": {
            "mean": sum(continent_counts) / len(continent_counts),
            "all_4_quadrants_pct": sum(1 for c in continent_counts if c == 4) / len(continent_counts) * 100,
        },
    }


# ---------------------------------------------------------------------------
# 2. Load balance
# ---------------------------------------------------------------------------

def eval_load_balance(n_icaos: int = 10000, k: int = K_HOME_CELLS) -> dict:
    """Measure how evenly bindings are distributed across cells."""
    rng = random.Random(42)
    icaos = [f"{rng.randint(0, 0xFFFFFF):06X}" for _ in range(n_icaos)]

    cell_load = Counter()
    for icao in icaos:
        for cell in home_cells(icao, k):
            cell_load[cell] += 1

    loads = list(cell_load.values())
    total_cells = len(_all_res2_cells())
    assigned_cells = len(loads)

    # Ideal: each cell gets n_icaos * k / total_cells bindings
    ideal_load = n_icaos * k / total_cells
    load_variance = sum((l - ideal_load) ** 2 for l in loads) / len(loads)
    load_std = math.sqrt(load_variance)
    max_load = max(loads)
    min_load = min(loads) if loads else 0

    # Coefficient of variation
    mean_load = sum(loads) / len(loads)
    cv = load_std / mean_load if mean_load > 0 else 0

    return {
        "n_icaos": n_icaos,
        "k": k,
        "total_cells": total_cells,
        "cells_with_bindings": assigned_cells,
        "cells_with_bindings_pct": assigned_cells / total_cells * 100,
        "ideal_load_per_cell": ideal_load,
        "actual_mean_load": mean_load,
        "std_load": load_std,
        "cv": cv,
        "max_load": max_load,
        "min_load": min_load,
        "max_over_ideal_ratio": max_load / ideal_load if ideal_load > 0 else 0,
    }


# ---------------------------------------------------------------------------
# 3. Lookup distance
# ---------------------------------------------------------------------------

def eval_lookup_distance(n_icaos: int = 500, n_query_points: int = 100, k: int = K_HOME_CELLS) -> dict:
    """Measure distance from random query points to nearest home cell."""
    rng = random.Random(42)
    icaos = [f"{rng.randint(0, 0xFFFFFF):06X}" for _ in range(n_icaos)]

    # Random query points on Earth's surface
    query_points = []
    for _ in range(n_query_points):
        lat = rng.uniform(-70, 70)
        lng = rng.uniform(-180, 180)
        query_points.append((lat, lng))

    min_distances = []
    for icao in icaos[:50]:  # sample for performance
        cells = home_cells(icao, k)
        centers = [h3.cell_to_latlng(c) for c in cells]

        for qlat, qlng in query_points:
            d_min = min(haversine_km(qlat, qlng, clat, clng) for clat, clng in centers)
            min_distances.append(d_min)

    min_distances.sort()
    return {
        "n_icaos_sampled": 50,
        "n_query_points": n_query_points,
        "k": k,
        "nearest_home_cell_km": {
            "mean": sum(min_distances) / len(min_distances),
            "median": min_distances[len(min_distances) // 2],
            "p90": min_distances[int(len(min_distances) * 0.9)],
            "p99": min_distances[int(len(min_distances) * 0.99)],
            "max": max(min_distances),
        },
    }


# ---------------------------------------------------------------------------
# 4. Consistency under cell removal
# ---------------------------------------------------------------------------

def eval_consistency(n_icaos: int = 1000, k: int = K_HOME_CELLS) -> dict:
    """Measure binding disruption when cells are added/removed."""
    rng = random.Random(42)
    icaos = [f"{rng.randint(0, 0xFFFFFF):06X}" for _ in range(n_icaos)]

    # Original home cells
    original = {icao: set(home_cells(icao, k)) for icao in icaos}

    # Simulate removing 1%, 5%, 10% of cells
    all_cells = list(_all_res2_cells())
    results = {}

    for remove_pct in [1, 5, 10]:
        n_remove = max(1, int(len(all_cells) * remove_pct / 100))
        removed = set(rng.sample(all_cells, n_remove))

        disrupted = 0
        bindings_moved = 0
        for icao in icaos:
            orig = original[icao]
            affected = orig & removed
            if affected:
                disrupted += 1
                bindings_moved += len(affected)

        results[f"remove_{remove_pct}pct"] = {
            "cells_removed": n_remove,
            "icaos_affected": disrupted,
            "icaos_affected_pct": disrupted / n_icaos * 100,
            "bindings_moved": bindings_moved,
            "bindings_moved_pct": bindings_moved / (n_icaos * k) * 100,
        }

    return results


# ---------------------------------------------------------------------------
# 5. Comparison vs alternatives
# ---------------------------------------------------------------------------

def _consistent_hash_home_cells(icao: str, k: int, all_cells: list[str]) -> list[str]:
    """Consistent hashing (ring-based) home cell assignment."""
    # Hash the ICAO to a position on the ring
    icao_hash = int(hashlib.sha256(icao.encode()).hexdigest(), 16)
    # Hash each cell to a position
    cell_positions = []
    for cell in all_cells:
        cell_hash = int(hashlib.sha256(cell.encode()).hexdigest(), 16)
        cell_positions.append((cell_hash, cell))
    cell_positions.sort()

    # Find k nearest cells clockwise on the ring
    n = len(cell_positions)
    # Binary search for position
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cell_positions[mid][0] < icao_hash:
            lo = mid + 1
        else:
            hi = mid

    result = []
    for i in range(k):
        idx = (lo + i) % n
        result.append(cell_positions[idx][1])
    return result


def _random_home_cells(icao: str, k: int, all_cells: list[str]) -> list[str]:
    """Random assignment (seeded by ICAO for determinism)."""
    rng = random.Random(icao)
    return rng.sample(all_cells, k)


def eval_comparison(n_icaos: int = 500, k: int = K_HOME_CELLS) -> dict:
    """Compare rendezvous hashing against consistent hashing and random assignment."""
    rng = random.Random(42)
    icaos = [f"{rng.randint(0, 0xFFFFFF):06X}" for _ in range(n_icaos)]
    all_cells = list(_all_res2_cells())

    methods = {
        "rendezvous": lambda icao: home_cells(icao, k),
        "consistent": lambda icao: _consistent_hash_home_cells(icao, k, all_cells),
        "random": lambda icao: _random_home_cells(icao, k, all_cells),
    }

    results = {}
    for name, fn in methods.items():
        # Load balance
        cell_load = Counter()
        spreads = []

        t_start = time.time()
        for icao in icaos:
            cells = fn(icao)
            for c in cells:
                cell_load[c] += 1
            # Geographic spread
            centers = [h3.cell_to_latlng(c) for c in cells]
            dists = []
            for i in range(len(centers)):
                for j in range(i + 1, len(centers)):
                    dists.append(haversine_km(centers[i][0], centers[i][1],
                                              centers[j][0], centers[j][1]))
            spreads.append(sum(dists) / len(dists) if dists else 0)
        t_elapsed = time.time() - t_start

        loads = list(cell_load.values())
        mean_load = sum(loads) / len(loads) if loads else 0
        std_load = math.sqrt(sum((l - mean_load) ** 2 for l in loads) / len(loads)) if loads else 0
        cv = std_load / mean_load if mean_load > 0 else 0

        results[name] = {
            "mean_spread_km": sum(spreads) / len(spreads),
            "min_spread_km": min(spreads),
            "load_cv": cv,
            "max_load": max(loads) if loads else 0,
            "cells_used": len(loads),
            "computation_time_s": t_elapsed,
            "per_lookup_us": t_elapsed / n_icaos * 1e6,
        }

    return results


# ---------------------------------------------------------------------------
# 6. Computation overhead
# ---------------------------------------------------------------------------

def eval_computation_overhead(n_trials: int = 100) -> dict:
    """Measure computation time for home_cells()."""
    rng = random.Random(42)
    icaos = [f"{rng.randint(0, 0xFFFFFF):06X}" for _ in range(n_trials)]

    # Warm up cache
    home_cells(icaos[0])

    times = []
    for icao in icaos:
        t0 = time.perf_counter()
        home_cells(icao)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6)  # microseconds

    times.sort()
    return {
        "n_trials": n_trials,
        "mean_us": sum(times) / len(times),
        "median_us": times[len(times) // 2],
        "p99_us": times[int(len(times) * 0.99)],
        "min_us": min(times),
        "max_us": max(times),
        "total_cells_evaluated": len(_all_res2_cells()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all_hash_evaluations() -> dict:
    results = {}

    print("1/6: Geographic distribution...")
    results["geographic_distribution"] = eval_geographic_distribution()

    print("2/6: Load balance...")
    results["load_balance"] = eval_load_balance()

    print("3/6: Lookup distance...")
    results["lookup_distance"] = eval_lookup_distance()

    print("4/6: Consistency under cell removal...")
    results["consistency"] = eval_consistency()

    print("5/6: Comparison vs alternatives...")
    results["comparison"] = eval_comparison()

    print("6/6: Computation overhead...")
    results["computation_overhead"] = eval_computation_overhead()

    return results


def print_hash_report(results: dict) -> None:
    print("\n" + "=" * 70)
    print("RENDEZVOUS HASH EVALUATION REPORT")
    print("=" * 70)

    geo = results["geographic_distribution"]
    print(f"\n--- Geographic Distribution (n={geo['n_icaos']}, K={geo['k']}) ---")
    print(f"  Min pairwise spread:  mean={geo['min_spread_km']['mean']:.0f} km, "
          f"p10={geo['min_spread_km']['p10']:.0f} km")
    print(f"  Avg pairwise spread:  mean={geo['avg_spread_km']['mean']:.0f} km")
    print(f"  All 4 quadrants:      {geo['quadrant_coverage']['all_4_quadrants_pct']:.1f}%")

    lb = results["load_balance"]
    print(f"\n--- Load Balance (n={lb['n_icaos']}, K={lb['k']}) ---")
    print(f"  Total cells:          {lb['total_cells']}")
    print(f"  Cells with bindings:  {lb['cells_with_bindings']} ({lb['cells_with_bindings_pct']:.1f}%)")
    print(f"  Ideal load/cell:      {lb['ideal_load_per_cell']:.2f}")
    print(f"  Actual mean load:     {lb['actual_mean_load']:.2f}")
    print(f"  Coeff of variation:   {lb['cv']:.4f}")
    print(f"  Max/ideal ratio:      {lb['max_over_ideal_ratio']:.2f}x")

    ld = results["lookup_distance"]
    nn = ld["nearest_home_cell_km"]
    print(f"\n--- Lookup Distance (K={ld['k']}) ---")
    print(f"  Mean dist to nearest home cell:   {nn['mean']:.0f} km")
    print(f"  Median:                           {nn['median']:.0f} km")
    print(f"  P90:                              {nn['p90']:.0f} km")
    print(f"  Max:                              {nn['max']:.0f} km")

    con = results["consistency"]
    print(f"\n--- Consistency (cell removal) ---")
    for key, data in con.items():
        print(f"  {key}: {data['icaos_affected_pct']:.1f}% ICAOs affected, "
              f"{data['bindings_moved_pct']:.1f}% bindings moved")

    comp = results["comparison"]
    print(f"\n--- Comparison vs Alternatives ---")
    print(f"  {'Method':<15} {'Spread (km)':<15} {'Load CV':<12} {'Time (μs)':<12}")
    for name, data in comp.items():
        print(f"  {name:<15} {data['mean_spread_km']:<15.0f} {data['load_cv']:<12.4f} {data['per_lookup_us']:<12.1f}")

    co = results["computation_overhead"]
    print(f"\n--- Computation Overhead ---")
    print(f"  Mean: {co['mean_us']:.1f} μs, Median: {co['median_us']:.1f} μs, P99: {co['p99_us']:.1f} μs")
    print(f"  Cells evaluated per lookup: {co['total_cells_evaluated']}")
    print("=" * 70)


def save_hash_results(results: dict, output_dir: str = "eval/results") -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "hash_eval.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nHash evaluation saved to {output_dir}/hash_eval.json")


def generate_hash_plots(results: dict, output_dir: str = "eval/results") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available, skipping hash plots")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Plot 1: Comparison bar chart
    comp = results["comparison"]
    methods = list(comp.keys())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    spreads = [comp[m]["mean_spread_km"] for m in methods]
    axes[0].bar(methods, spreads, color=["#2196F3", "#FF9800", "#4CAF50"])
    axes[0].set_ylabel("Mean Spread (km)")
    axes[0].set_title("Geographic Spread")

    cvs = [comp[m]["load_cv"] for m in methods]
    axes[1].bar(methods, cvs, color=["#2196F3", "#FF9800", "#4CAF50"])
    axes[1].set_ylabel("Load CV (lower=better)")
    axes[1].set_title("Load Balance")

    times = [comp[m]["per_lookup_us"] for m in methods]
    axes[2].bar(methods, times, color=["#2196F3", "#FF9800", "#4CAF50"])
    axes[2].set_ylabel("Time per lookup (μs)")
    axes[2].set_title("Computation Cost")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "hash_comparison.png"), dpi=150)
    plt.close()

    # Plot 2: Consistency
    con = results["consistency"]
    pcts = [1, 5, 10]
    affected = [con[f"remove_{p}pct"]["icaos_affected_pct"] for p in pcts]
    moved = [con[f"remove_{p}pct"]["bindings_moved_pct"] for p in pcts]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(pcts))
    width = 0.35
    ax.bar(x - width/2, affected, width, label="ICAOs affected (%)", color="#2196F3")
    ax.bar(x + width/2, moved, width, label="Bindings moved (%)", color="#FF9800")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}%" for p in pcts])
    ax.set_xlabel("Cells Removed")
    ax.set_ylabel("Disruption (%)")
    ax.set_title("Rendezvous Hash Consistency Under Cell Removal")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "hash_consistency.png"), dpi=150)
    plt.close()

    print(f"Hash plots saved to {output_dir}/")


if __name__ == "__main__":
    results = run_all_hash_evaluations()
    print_hash_report(results)
    save_hash_results(results)
    generate_hash_plots(results)
