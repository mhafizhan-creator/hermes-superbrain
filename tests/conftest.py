# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Pytest configuration for superbrain.

Adds the repo root and the Hermes agent source to sys.path so tests can import
both the standalone orchestrator and the Hermes plugin.
"""

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# Add gateway directory FIRST so it takes precedence over hermes-agent's gateway
GATEWAY_ROOT = os.environ.get("SUPERBRAIN_GATEWAY_ROOT")
if not GATEWAY_ROOT:
    candidates = [
        os.path.join(REPO_ROOT, "gateway"),
        os.path.join(os.path.dirname(REPO_ROOT), "gateway"),
        os.path.join(os.path.expanduser("~"), "gateway"),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            GATEWAY_ROOT = cand
            break
    else:
        GATEWAY_ROOT = os.path.join(REPO_ROOT, "gateway")
if GATEWAY_ROOT not in sys.path:
    sys.path.insert(0, GATEWAY_ROOT)

HERMES_AGENT = os.environ.get("SUPERBRAIN_HERMES_AGENT_ROOT") or os.path.join(os.path.expanduser("~"), "AppData", "Local", "hermes", "hermes-agent")
if HERMES_AGENT not in sys.path:
    sys.path.insert(0, HERMES_AGENT)

from mock_server import SCENARIO  # noqa: E402

# Set required env vars for auth tests
# These are test-only values; production uses secure secrets from env
os.environ.setdefault("SUPERBRAIN_JWT_SECRET", "test-jwt-secret-key-for-testing-only")
os.environ.setdefault("SUPERBRAIN_LOCAL_API_KEY", "test-local-api-key-for-testing-only")


@pytest.fixture(autouse=True)
def reset_scenario():
    """Reset mutable mock-scenario state before every test to prevent leakage."""
    SCENARIO["mode"] = "resolved"
    SCENARIO["first_synthesize_unresolved"] = False
    SCENARIO["decompose_payload"] = None
    SCENARIO["solve_payload"] = None
    SCENARIO["synthesize_payload"] = None
    yield
