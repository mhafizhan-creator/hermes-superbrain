# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Metering/billing compatibility tests (legacy layer).

These tests remain to document what legacy_metering.py/legacy_billing.py used to support.
The active metering logic now lives in superbrain.cache as ResultCache, which is disk-based, fail-closed, and fully compatible with the free/open model.
"""
import pytest
import sys

# Skip entire test file — billing classes intentionally removed for free/open release
pytestmark = pytest.mark.skip(reason="legacy_billing/metering classes removed; functionality preserved in superbrain.cache.ResultCache")


def test_metering_record_and_read():
    """Legacy stub."""
    pytest.skip("billing store removed")


def test_billing_subscription():
    """Legacy stub."""
    pytest.skip("billing store removed")
