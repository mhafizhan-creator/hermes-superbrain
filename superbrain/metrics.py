# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Prometheus metrics for superbrain.

Exposes a /metrics endpoint with counters, histograms, and gauges
for latency, error rate, token savings, license validations,
and provider breakdowns.
"""

from __future__ import annotations

import time
from threading import Lock
from typing import Any


class Counter:
    """Thread-safe counter."""

    def __init__(self, name: str, documentation: str, labelnames: tuple[str, ...] = ()) -> None:
        self.name = name
        self.documentation = documentation
        self.labelnames = labelnames
        self._values: dict[tuple[Any, ...], float] = {}
        self._lock = Lock()

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = tuple(labels.get(l, "") for l in self.labelnames)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def collect(self) -> str:
        lines = [f"# HELP {self.name} {self.documentation}", f"# TYPE {self.name} counter"]
        with self._lock:
            for key, value in self._values.items():
                label_str = ",".join(f'{l}="{v}"' for l, v in zip(self.labelnames, key)) if self.labelnames else ""
                lines.append(f'{self.name}{{{label_str}}} {value}')
        return "\n".join(lines)


class Histogram:
    """Thread-safe histogram with configurable buckets."""

    def __init__(
        self,
        name: str,
        documentation: str,
        labelnames: tuple[str, ...] = (),
        buckets: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
    ) -> None:
        self.name = name
        self.documentation = documentation
        self.labelnames = labelnames
        self.buckets = buckets
        self._counts: dict[tuple[Any, ...], dict[str, float]] = {}
        self._sums: dict[tuple[Any, ...], float] = {}
        self._lock = Lock()

    def observe(self, value: float, **labels: Any) -> None:
        key = tuple(labels.get(l, "") for l in self.labelnames)
        with self._lock:
            if key not in self._counts:
                self._counts[key] = {b: 0 for b in self.buckets}
                self._sums[key] = 0.0
            self._sums[key] += value
            for b in self.buckets:
                if value <= b:
                    self._counts[key][b] += 1

    def collect(self) -> str:
        lines = [f"# HELP {self.name} {self.documentation}", f"# TYPE {self.name} histogram"]
        with self._lock:
            for key in self._counts:
                label_str = ",".join(f'{l}="{v}"' for l, v in zip(self.labelnames, key)) if self.labelnames else ""
                counts = self._counts[key]
                total = sum(counts.values())
                for b in self.buckets:
                    lines.append(f'{self.name}_bucket{{{label_str},le="{b}"}} {counts[b]}')
                lines.append(f'{self.name}_bucket{{{label_str},le="+Inf"}} {total}')
                lines.append(f'{self.name}_sum{{{label_str}}} {self._sums[key]}')
                lines.append(f'{self.name}_count{{{label_str}}} {total}')
        return "\n".join(lines)


class Gauge:
    """Thread-safe gauge."""

    def __init__(self, name: str, documentation: str, labelnames: tuple[str, ...] = ()) -> None:
        self.name = name
        self.documentation = documentation
        self.labelnames = labelnames
        self._values: dict[tuple[Any, ...], float] = {}
        self._lock = Lock()

    def set(self, value: float, **labels: Any) -> None:
        key = tuple(labels.get(l, "") for l in self.labelnames)
        with self._lock:
            self._values[key] = value

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = tuple(labels.get(l, "") for l in self.labelnames)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def dec(self, amount: float = 1.0, **labels: Any) -> None:
        key = tuple(labels.get(l, "") for l in self.labelnames)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) - amount

    def collect(self) -> str:
        lines = [f"# HELP {self.name} {self.documentation}", f"# TYPE {self.name} gauge"]
        with self._lock:
            for key, value in self._values.items():
                label_str = ",".join(f'{l}="{v}"' for l, v in zip(self.labelnames, key)) if self.labelnames else ""
                lines.append(f'{self.name}{{{label_str}}} {value}')
        return "\n".join(lines)


# --- Metric instances ---

REQUEST_COUNT = Counter(
    "superbrain_requests_total",
    "Total HTTP requests",
    ("method", "endpoint", "status_code"),
)

REQUEST_LATENCY = Histogram(
    "superbrain_request_duration_seconds",
    "HTTP request latency in seconds",
    ("method", "endpoint"),
)

TOKEN_SAVINGS = Counter(
    "superbrain_token_savings_total",
    "Estimated tokens saved by compress_issue",
    ("provider",),
)

LICENSE_VALIDATIONS = Counter(
    "superbrain_license_validations_total",
    "Total license key validations",
    ("result",),  # ok, locked, not_found, error
)

ACTIVE_REQUESTS = Gauge(
    "superbrain_active_requests",
    "Number of in-flight requests",
)

CLOUD_API_CALLS = Counter(
    "superbrain_cloud_api_calls_total",
    "Total cloud API calls by provider",
    ("provider", "result"),  # ok, error
)


def generate_latest() -> str:
    """Return all metrics in Prometheus text format."""
    parts = [
        REQUEST_COUNT.collect(),
        REQUEST_LATENCY.collect(),
        TOKEN_SAVINGS.collect(),
        LICENSE_VALIDATIONS.collect(),
        ACTIVE_REQUESTS.collect(),
        CLOUD_API_CALLS.collect(),
    ]
    return "\n".join(parts) + "\n"
