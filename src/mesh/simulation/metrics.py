"""Metrics collection and reporting for simulation evaluation."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MessageMetric:
    """Metrics for a single message delivery."""

    msg_id: str
    src_icao: str
    dst_icao: str
    delivered: bool
    latency_s: float
    hops: int
    used_satellite: bool
    used_forwarding: bool
    route_type: str  # "continental", "oceanic", "polar"
    send_time: float = 0.0
    deliver_time: float = 0.0


@dataclass
class HandoffMetric:
    """Metrics for a cell handoff event."""

    icao: str
    old_cell: str
    new_cell: str
    handoff_time_s: float
    messages_during_handoff: int
    messages_delivered: int
    forwarding_used: bool


@dataclass
class SpoofMetric:
    """Metrics for spoof detection."""

    icao: str
    is_actual_spoof: bool  # ground truth
    detected_as_spoof: bool  # system's determination
    divergence_km: float
    mlat_stations: int


@dataclass
class MetricsCollector:
    """Collects and aggregates all simulation metrics."""

    message_metrics: list[MessageMetric] = field(default_factory=list)
    handoff_metrics: list[HandoffMetric] = field(default_factory=list)
    spoof_metrics: list[SpoofMetric] = field(default_factory=list)

    # --- Message Delivery ---

    def record_message(self, metric: MessageMetric) -> None:
        self.message_metrics.append(metric)

    def delivery_rate(self, route_type: str | None = None) -> float:
        msgs = self._filter_msgs(route_type)
        if not msgs:
            return 0.0
        return sum(1 for m in msgs if m.delivered) / len(msgs)

    def avg_latency(self, route_type: str | None = None) -> float:
        msgs = [m for m in self._filter_msgs(route_type) if m.delivered]
        if not msgs:
            return 0.0
        return statistics.mean(m.latency_s for m in msgs)

    def median_latency(self, route_type: str | None = None) -> float:
        latencies = [m.latency_s for m in self._filter_msgs(route_type) if m.delivered]
        if not latencies:
            return 0.0
        return statistics.median(latencies)

    def p95_latency(self, route_type: str | None = None) -> float:
        latencies = sorted(m.latency_s for m in self._filter_msgs(route_type) if m.delivered)
        if not latencies:
            return 0.0
        idx = int(len(latencies) * 0.95)
        return latencies[min(idx, len(latencies) - 1)]

    def satellite_rate(self, route_type: str | None = None) -> float:
        msgs = self._filter_msgs(route_type)
        if not msgs:
            return 0.0
        return sum(1 for m in msgs if m.used_satellite) / len(msgs)

    def _filter_msgs(self, route_type: str | None) -> list[MessageMetric]:
        if route_type is None:
            return self.message_metrics
        return [m for m in self.message_metrics if m.route_type == route_type]

    def _route_type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for m in self.message_metrics:
            counts[m.route_type] = counts.get(m.route_type, 0) + 1
        return counts

    # --- Handoff Reliability ---

    def record_handoff(self, metric: HandoffMetric) -> None:
        self.handoff_metrics.append(metric)

    def handoff_delivery_rate(self) -> float:
        if not self.handoff_metrics:
            return 0.0
        total_msgs = sum(h.messages_during_handoff for h in self.handoff_metrics)
        total_delivered = sum(h.messages_delivered for h in self.handoff_metrics)
        if total_msgs == 0:
            return 1.0
        return total_delivered / total_msgs

    def avg_handoff_time(self) -> float:
        if not self.handoff_metrics:
            return 0.0
        return statistics.mean(h.handoff_time_s for h in self.handoff_metrics)

    def forwarding_usage_rate(self) -> float:
        if not self.handoff_metrics:
            return 0.0
        return sum(1 for h in self.handoff_metrics if h.forwarding_used) / len(
            self.handoff_metrics
        )

    # --- Spoof Detection ---

    def record_spoof_check(self, metric: SpoofMetric) -> None:
        self.spoof_metrics.append(metric)

    def spoof_true_positive_rate(self) -> float:
        actual = [m for m in self.spoof_metrics if m.is_actual_spoof]
        if not actual:
            return 0.0
        return sum(1 for m in actual if m.detected_as_spoof) / len(actual)

    def spoof_false_positive_rate(self) -> float:
        clean = [m for m in self.spoof_metrics if not m.is_actual_spoof]
        if not clean:
            return 0.0
        return sum(1 for m in clean if m.detected_as_spoof) / len(clean)

    def spoof_accuracy(self) -> float:
        if not self.spoof_metrics:
            return 0.0
        correct = sum(
            1
            for m in self.spoof_metrics
            if m.is_actual_spoof == m.detected_as_spoof
        )
        return correct / len(self.spoof_metrics)

    # --- Summary Report ---

    def summary(self) -> dict:
        return {
            "message_delivery": {
                "total": len(self.message_metrics),
                "delivery_rate": self.delivery_rate(),
                "delivery_rate_continental": self.delivery_rate("continental"),
                "delivery_rate_oceanic": self.delivery_rate("oceanic"),
                "delivery_rate_polar": self.delivery_rate("polar"),
                "delivery_rate_sparse": self.delivery_rate("sparse"),
                "delivery_rate_remote": self.delivery_rate("remote"),
                "avg_latency_s": self.avg_latency(),
                "median_latency_s": self.median_latency(),
                "p95_latency_s": self.p95_latency(),
                "satellite_rate": self.satellite_rate(),
                "satellite_rate_continental": self.satellite_rate("continental"),
                "satellite_rate_oceanic": self.satellite_rate("oceanic"),
                "satellite_rate_polar": self.satellite_rate("polar"),
                "route_type_counts": self._route_type_counts(),
            },
            "handoff": {
                "total_handoffs": len(self.handoff_metrics),
                "delivery_rate_during_handoff": self.handoff_delivery_rate(),
                "avg_handoff_time_s": self.avg_handoff_time(),
                "forwarding_usage_rate": self.forwarding_usage_rate(),
            },
            "spoof_detection": {
                "total_checks": len(self.spoof_metrics),
                "true_positive_rate": self.spoof_true_positive_rate(),
                "false_positive_rate": self.spoof_false_positive_rate(),
                "accuracy": self.spoof_accuracy(),
            },
        }

    def print_report(self) -> None:
        s = self.summary()
        print("\n" + "=" * 60)
        print("SIMULATION RESULTS")
        print("=" * 60)

        print("\n--- Message Delivery ---")
        md = s["message_delivery"]
        print(f"  Total messages:       {md['total']}")
        print(f"  Delivery rate:        {md['delivery_rate']:.1%}")
        rtc = md.get("route_type_counts", {})
        for rt in ["continental", "oceanic", "polar", "sparse", "remote"]:
            count = rtc.get(rt, 0)
            if count > 0:
                dr = md.get(f"delivery_rate_{rt}", 0)
                sr = md.get(f"satellite_rate_{rt}", 0) if f"satellite_rate_{rt}" in md else "n/a"
                sat_str = f", sat={sr:.1%}" if isinstance(sr, float) else ""
                print(f"    {rt:<15} {count:>4} msgs, delivery={dr:.1%}{sat_str}")
        print(f"  Avg latency:          {md['avg_latency_s']:.4f}s")
        print(f"  Median latency:       {md['median_latency_s']:.4f}s")
        print(f"  P95 latency:          {md['p95_latency_s']:.4f}s")
        print(f"  Satellite fallback:   {md['satellite_rate']:.1%}")

        print("\n--- Handoff Reliability ---")
        ho = s["handoff"]
        print(f"  Total handoffs:       {ho['total_handoffs']}")
        print(f"  Delivery during HO:   {ho['delivery_rate_during_handoff']:.1%}")
        print(f"  Avg handoff time:     {ho['avg_handoff_time_s']:.3f}s")
        print(f"  Forwarding used:      {ho['forwarding_usage_rate']:.1%}")

        print("\n--- Spoof Detection ---")
        sp = s["spoof_detection"]
        print(f"  Total checks:         {sp['total_checks']}")
        print(f"  True positive rate:   {sp['true_positive_rate']:.1%}")
        print(f"  False positive rate:  {sp['false_positive_rate']:.1%}")
        print(f"  Accuracy:             {sp['accuracy']:.1%}")
        print("=" * 60)
