# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Benchmark harness for compress_issue token savings.

Measures real token reduction on representative long prompts.
Run with: python -m tests.integration.benchmark_compression
"""

from __future__ import annotations

import json
import statistics
import time

from superbrain.wsgi import compress_issue, estimate_tokens


LONG_PROMPTS = [
    # Technical architecture doc
    """
    The implementation of a microservices-based architecture requires careful consideration
    of service boundaries, data consistency patterns, inter-service communication protocols,
    and deployment strategies. Each service should be independently deployable, loosely
    coupled, and highly cohesive. Communication between services can use synchronous
    protocols like HTTP/REST or gRPC, or asynchronous messaging via event buses like
    Kafka or RabbitMQ. Data consistency can be achieved through saga patterns, event
    sourcing, or CQRS. Deployment options include Kubernetes, serverless platforms,
    or traditional VM-based infrastructure. Observability requires distributed tracing,
    centralized logging, and metrics aggregation across all services.
    """,
    # Security audit report
    """
    The security assessment of the cloud infrastructure revealed multiple findings
    across identity and access management, network security, data protection, and
    monitoring categories. IAM findings include over-privileged service accounts,
    missing multi-factor authentication on root accounts, and unused access keys.
    Network security findings include open security group rules, missing WAF
    configuration, and unencrypted data in transit. Data protection findings include
    unencrypted EBS volumes, missing backup policies, and over-permissive S3 buckets.
    Monitoring findings include missing CloudTrail logs, incomplete GuardDuty coverage,
    and no automated remediation playbooks. Each finding has been assigned a severity
    rating and remediation priority based on exploitability and business impact.
    """,
    # API documentation
    """
    The REST API provides endpoints for managing users, products, orders, and
    payments. The users endpoint supports CRUD operations with filtering by
    email, role, and status. The products endpoint supports category filtering,
    price range queries, and inventory tracking. The orders endpoint supports
    order creation, status updates, and cancellation with idempotency keys.
    The payments endpoint supports card processing, refund initiation, and
    webhook notification for asynchronous payment events. All endpoints require
    OAuth 2.0 bearer tokens and support pagination via cursor-based parameters.
    Rate limits are enforced per API key with tier-based quotas: free tier
    allows 60 requests per minute, pro tier 300, enterprise tier 6000.
    """,
    # Incident postmortem
    """
    The incident on 2024-01-15 affected the payment processing service for 47 minutes
    between 14:23 and 15:10 UTC. Root cause was a database connection pool exhaustion
    caused by a missing connection close in the retry logic of the payment gateway
    adapter. The incident triggered 12,000 failed payment attempts affecting
    approximately 3,400 customers. Mitigation involved restarting the payment
    service pods, increasing connection pool limits, and deploying a patch to
    ensure connections are always closed in finally blocks. Remediation includes
    adding connection pool monitoring, circuit breakers for external dependencies,
    and chaos engineering tests for database failure scenarios.
    """,
]


def benchmark() -> None:
    results = []
    for i, prompt in enumerate(LONG_PROMPTS):
        original_tokens = estimate_tokens(prompt)
        compressed, saved = compress_issue(prompt)
        compressed_tokens = estimate_tokens(compressed)
        savings_pct = (saved / original_tokens * 100) if original_tokens else 0

        results.append({
            "prompt": i + 1,
            "original_chars": len(prompt),
            "original_tokens": original_tokens,
            "compressed_chars": len(compressed),
            "compressed_tokens": compressed_tokens,
            "saved_tokens": saved,
            "savings_pct": round(savings_pct, 1),
        })

    print("=" * 70)
    print("compress_issue Token Savings Benchmark")
    print("=" * 70)
    for r in results:
        print(
            f"Prompt {r['prompt']}: "
            f"{r['original_tokens']} -> {r['compressed_tokens']} tokens "
            f"({r['saved_tokens']} saved, {r['savings_pct']}%)"
        )

    avg_savings = statistics.mean(r["savings_pct"] for r in results)
    print("-" * 70)
    print(f"Average token savings: {avg_savings:.1f}%")
    print("=" * 70)


if __name__ == "__main__":
    benchmark()
