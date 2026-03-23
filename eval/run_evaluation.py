"""Run all evaluation scenarios and generate results for the paper."""

from __future__ import annotations

import json
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mesh.simulation.scenario import (
    build_continental_scenario,
    build_oceanic_scenario,
    build_transpacific_scenario,
    build_polar_scenario,
    build_spoof_scenario,
    build_station_failure_scenario,
    build_high_density_scenario,
    build_multi_route_scenario,
)
from mesh.simulation.runner import SimulationRunner


def run_scenario(name: str, scenario, max_time: float | None = None) -> dict:
    print(f"\n{'=' * 60}")
    print(f"Running: {name}")
    print(f"  Stations: {len(scenario.ground_stations)}")
    print(f"  Flights:  {len(scenario.flights)}")
    if scenario.station_failure_rate > 0:
        print(f"  Station failure: {scenario.station_failure_rate:.0%} at t={scenario.station_failure_time_s:.0f}s")
    if scenario.spoof_targets:
        print(f"  Spoof targets: {len(scenario.spoof_targets)}")
    print(f"  Duration: {scenario.duration_s / 3600:.1f}h")
    print(f"{'=' * 60}")

    runner = SimulationRunner(scenario, seed=42)
    mt = max_time or scenario.duration_s
    metrics = runner.run(max_time=mt)
    metrics.print_report()
    return metrics.summary()


def run_all() -> dict:
    results = {}

    # Core scenarios
    results["continental"] = run_scenario(
        "Continental (SIN→SYD)", build_continental_scenario())

    results["oceanic"] = run_scenario(
        "Oceanic (LHR→JFK)", build_oceanic_scenario())

    results["transpacific"] = run_scenario(
        "Transpacific (SYD→LAX)", build_transpacific_scenario())

    results["polar"] = run_scenario(
        "Polar (LAX→FRA)", build_polar_scenario())

    # Security
    results["spoof"] = run_scenario(
        "Spoof Detection (DXB→SIN)", build_spoof_scenario())

    # Stress tests
    results["station_failure"] = run_scenario(
        "Station Failure (SIN→HND, 40% fail)", build_station_failure_scenario())

    results["high_density"] = run_scenario(
        "High Density (10 European flights)", build_high_density_scenario())

    results["multi_route"] = run_scenario(
        "Multi-Route (4 diverse)", build_multi_route_scenario())

    return results


def save_results(results: dict, output_dir: str = "eval/results") -> None:
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_dir}/results.json")

    csv_path = os.path.join(output_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Scenario", "Total Messages", "Delivery Rate",
            "Avg Latency (s)", "Median Latency (s)", "P95 Latency (s)",
            "Satellite Rate", "Handoffs", "Handoff Delivery Rate",
            "Spoof TPR", "Spoof FPR", "Spoof Accuracy",
        ])
        for name, data in results.items():
            md = data["message_delivery"]
            ho = data["handoff"]
            sp = data["spoof_detection"]
            writer.writerow([
                name,
                md["total"],
                f"{md['delivery_rate']:.4f}",
                f"{md['avg_latency_s']:.4f}",
                f"{md['median_latency_s']:.4f}",
                f"{md['p95_latency_s']:.4f}",
                f"{md['satellite_rate']:.4f}",
                ho["total_handoffs"],
                f"{ho['delivery_rate_during_handoff']:.4f}",
                f"{sp['true_positive_rate']:.4f}",
                f"{sp['false_positive_rate']:.4f}",
                f"{sp['accuracy']:.4f}",
            ])
    print(f"Summary saved to {csv_path}")


def generate_plots(results: dict, output_dir: str = "eval/results") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    os.makedirs(output_dir, exist_ok=True)
    scenarios = list(results.keys())
    colors = plt.cm.Set2(np.linspace(0, 1, len(scenarios)))

    # 1. Delivery rate by scenario
    fig, ax = plt.subplots(figsize=(10, 5))
    rates = [results[s]["message_delivery"]["delivery_rate"] * 100 for s in scenarios]
    bars = ax.bar(scenarios, rates, color=colors)
    ax.set_ylabel("Delivery Rate (%)")
    ax.set_title("Message Delivery Rate by Scenario")
    ax.set_ylim(0, 105)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "delivery_rate.png"), dpi=150)
    plt.close()

    # 2. Latency comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    mesh_lat = [results[s]["message_delivery"]["avg_latency_s"] for s in scenarios]
    sat_base = [15.0] * len(scenarios)
    x = np.arange(len(scenarios))
    width = 0.35
    ax.bar(x - width / 2, mesh_lat, width, label="Aero-Mesh", color="#2196F3")
    ax.bar(x + width / 2, sat_base, width, label="Satellite ACARS", color="#FF9800")
    ax.set_ylabel("Average Latency (s)")
    ax.set_title("Latency: Aero-Mesh vs Satellite ACARS")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=30, ha="right")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "latency_comparison.png"), dpi=150)
    plt.close()

    # 3. Satellite fallback rate
    fig, ax = plt.subplots(figsize=(10, 5))
    sat_rates = [results[s]["message_delivery"]["satellite_rate"] * 100 for s in scenarios]
    bars = ax.bar(scenarios, sat_rates, color=colors)
    ax.set_ylabel("Satellite Fallback Rate (%)")
    ax.set_title("Satellite Usage by Scenario")
    ax.axhline(y=5, color="r", linestyle="--", alpha=0.5, label="5% target")
    ax.legend()
    for bar, rate in zip(bars, sat_rates):
        if rate > 0.1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{rate:.1f}%", ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "satellite_usage.png"), dpi=150)
    plt.close()

    # 4. Spoof detection
    spoof_data = results.get("spoof", {}).get("spoof_detection", {})
    if spoof_data.get("total_checks", 0) > 0:
        fig, ax = plt.subplots(figsize=(6, 5))
        tpr = spoof_data["true_positive_rate"]
        fpr = spoof_data["false_positive_rate"]
        ax.plot([0, fpr, 1], [0, tpr, 1], "b-o", linewidth=2, markersize=10)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Spoof Detection Performance")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.annotate(f"TPR={tpr:.2f}\nFPR={fpr:.2f}",
                    xy=(fpr, tpr), xytext=(fpr + 0.15, tpr - 0.15),
                    arrowprops=dict(arrowstyle="->"), fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "spoof_detection.png"), dpi=150)
        plt.close()

    # 5. Latency breakdown by route type
    fig, ax = plt.subplots(figsize=(10, 5))
    route_types = ["continental", "oceanic", "polar", "sparse", "remote"]
    for i, s in enumerate(scenarios):
        md = results[s]["message_delivery"]
        for rt in route_types:
            key = f"delivery_rate_{rt}"
            if key in md and md[key] > 0:
                ax.scatter(i, md.get(f"avg_latency_s", 0), label=f"{s}/{rt}" if i == 0 else "", s=60)
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(scenarios, rotation=30, ha="right")
    ax.set_ylabel("Avg Latency (s)")
    ax.set_title("Latency by Scenario")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "latency_by_scenario.png"), dpi=150)
    plt.close()

    print(f"\nPlots saved to {output_dir}/")


if __name__ == "__main__":
    results = run_all()
    save_results(results)
    generate_plots(results)

    print("\n\nFinal Summary:")
    print("-" * 80)
    print(f"{'Scenario':<20} {'Delivery':>10} {'Latency':>10} {'Satellite':>10} {'Handoffs':>10}")
    print("-" * 80)
    for name, data in results.items():
        md = data["message_delivery"]
        ho = data["handoff"]
        print(f"{name:<20} {md['delivery_rate']:>9.1%} {md['avg_latency_s']:>9.3f}s "
              f"{md['satellite_rate']:>9.1%} {ho['total_handoffs']:>10d}")
