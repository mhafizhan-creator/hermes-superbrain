# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for superbrain/fiber_toolkit.py — deterministic fiber calculators.

Pure-Python, no model needed. Every case uses synthetic inputs so the suite is
fast and runs on any machine.
"""
from __future__ import annotations

import pytest

from superbrain.fiber_toolkit import (
    LossBudget,
    dbm_to_mw,
    bidirectional_splice_loss_db,
    call_tool,
    check_claimed_value,
    dwdm_channel_spacing_ghz,
    link_loss_budget,
    max_reach_km,
    mw_to_dbm,
    otdr_distance_m,
    otdr_resolution_m,
    power_margin_db,
    splitter_loss_db,
    total_dispersion_ps,
)


class TestLinkLossBudget:
    def test_12km_1550_6_splices_2_connectors(self):
        # fiber 12*0.25=3.0 + splices 6*0.1=0.6 + connectors 2*0.4=0.8 = 4.4
        b = link_loss_budget(12, 1550, splices=6, connectors=2)
        assert isinstance(b, LossBudget)
        assert b.fiber_db == 3.0
        assert b.splices_db == 0.6
        assert b.connectors_db == 0.8
        assert b.splitter_db == 0.0
        assert b.total_db == 4.4

    def test_negative_length_rejected(self):
        with pytest.raises(ValueError):
            link_loss_budget(-1, 1550)

    def test_unsupported_wavelength_requires_atten(self):
        with pytest.raises(ValueError):
            link_loss_budget(10, 1490)

    def test_splitter_1_32(self):
        b = link_loss_budget(0, 1550, split_ratio=32)
        # ideal 10*log10(32)=15.05 + excess 1.5 = 16.55
        assert b.splitter_db == pytest.approx(16.55, abs=0.01)


class TestPowerMargin:
    def test_positive_margin(self):
        # tx 0 dBm - rx -28 dBm = 28 dB; 28 - 4.4 loss - 3 safety = 20.6
        m = power_margin_db(0.0, -28.0, 4.4)
        assert m == 20.6

    def test_negative_margin(self):
        m = power_margin_db(0.0, -28.0, 40.0)
        assert m < 0

    def test_negative_loss_rejected(self):
        with pytest.raises(ValueError):
            power_margin_db(0.0, -28.0, -1.0)


class TestMaxReach:
    def test_max_reach_12km_budget(self):
        # tx 0, rx -28, safety 3, fixed loss 0.6+0.8=1.4, available = 28-3-1.4=23.6
        # atten 0.25 dB/km -> 23.6/0.25 = 94.4 km
        r = max_reach_km(0.0, -28.0, 1550, splices=6, connectors=2)
        assert r == pytest.approx(94.4, abs=0.1)

    def test_cannot_meet_margin_returns_zero(self):
        # tx 0, rx -28, safety 30 -> available negative -> 0 km
        r = max_reach_km(0.0, -28.0, 1550, safety_db=30.0)
        assert r == 0.0


class TestOTDR:
    def test_distance_100us(self):
        # c * 100e-6 / (2 * 1.468) = 299792458 * 1e-4 / 2.936 ≈ 10211 m
        d = otdr_distance_m(100e-6)
        assert abs(d - 10211.0) < 1

    def test_resolution_10ns(self):
        # c * 10e-9 / (2 * 1.468) ≈ 1.02 m
        r = otdr_resolution_m(10e-9)
        assert abs(r - 1.02) < 0.02

    def test_negative_time_rejected(self):
        with pytest.raises(ValueError):
            otdr_distance_m(-1.0)


class TestBidirectionalSpliceLoss:
    def test_gainer_averages_out(self):
        # (-0.08 + 0.22) / 2 = 0.07
        assert bidirectional_splice_loss_db(-0.08, 0.22) == 0.07

    def test_symmetric(self):
        assert bidirectional_splice_loss_db(0.1, 0.1) == 0.1


class TestSplitterLoss:
    def test_1_2_approx_3_db(self):
        assert splitter_loss_db(2) == pytest.approx(3.0 + 1.5, abs=0.01)

    def test_1_64_approx_18_db(self):
        # 10*log10(64) = 18.06 + excess 1.5 = 19.56
        assert splitter_loss_db(64) == pytest.approx(19.56, abs=0.01)

    def test_ratio_1_no_loss(self):
        assert splitter_loss_db(1) == 1.5  # just excess


class TestDWDM:
    def test_channel_spacing_positive(self):
        assert dwdm_channel_spacing_ghz(100.0) == 100.0

    def test_spacing_rejected(self):
        with pytest.raises(ValueError):
            dwdm_channel_spacing_ghz(0)


class TestDbmMw:
    def test_round_trip(self):
        assert mw_to_dbm(dbm_to_mw(10.0)) == pytest.approx(10.0, abs=0.01)

    def test_1mw_is_0_dbm(self):
        assert dbm_to_mw(0.0) == 1.0

    def test_negative_mw_rejected(self):
        with pytest.raises(ValueError):
            mw_to_dbm(0.0)


class TestDispersion:
    def test_total_dispersion(self):
        # D=17 ps/nm/km, L=80 km, dλ=0.1 nm -> 136 ps
        d = total_dispersion_ps(17.0, 80.0, 0.1)
        assert d == 136.0

    def test_negative_rejected(self):
        with pytest.raises(ValueError):
            total_dispersion_ps(17.0, -1.0, 0.1)


def test_call_tool_valid():
    out = call_tool("link_loss_budget", {"length_km": 12, "wavelength_nm": 1550, "splices": 6, "connectors": 2})
    assert out["ok"] is True
    assert out["result"]["total_db"] == 4.4


def test_call_tool_unknown():
    out = call_tool("make_coffee", {})
    assert out["ok"] is False
    assert "unknown tool" in out["error"]


def test_call_tool_bad_args():
    out = call_tool("link_loss_budget", {"length_km": -1})
    assert out["ok"] is False
    assert "error" in out


def test_check_claimed_value_match():
    res = check_claimed_value("link_loss_budget",
                              {"length_km": 12, "wavelength_nm": 1550,
                               "splices": 6, "connectors": 2},
                              claimed_value="4.4")
    assert res["passed"] is True
    assert res["computed"] == 4.4


def test_check_claimed_value_mismatch():
    res = check_claimed_value("link_loss_budget",
                              {"length_km": 12, "wavelength_nm": 1550,
                               "splices": 6, "connectors": 2},
                              claimed_value="99.9")
    assert res["passed"] is False
    assert res["computed"] == 4.4
    assert res["claimed"] == 99.9


def test_check_claimed_value_unverified():
    res = check_claimed_value("link_loss_budget",
                              {"length_km": 12, "wavelength_nm": 1550,
                               "splices": 6, "connectors": 2},
                              claimed_value="not a number")
    assert res["passed"] is None


def test_call_tool_never_raises():
    """call_tool never raises, returns error dict instead."""
    assert call_tool("nonexistent_tool", {})["ok"] is False
    assert call_tool("link_loss_budget", {"length_km": -5})["ok"] is False
