# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Deterministic fiber-network calculators.

Pure Python, no external deps. All defaults are **typical planning figures** —
replace them with your own cable datasheets, splice specs and project standards
before production use.

Each function validates its arguments and raises ValueError on bad input, so the
reasoning loop can reject and re-ask once.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log10

C_M_PER_S = 299_792_458.0  # speed of light

# ---------------------------------------------------------------------------
# Typical defaults (placeholders — override with your own specs)
# ---------------------------------------------------------------------------

DEFAULT_ATTEN_DB_PER_KM = {1310: 0.35, 1550: 0.25, 1625: 0.30}  # SMF, typical
DEFAULT_SPLICE_DB = 0.10  # fusion splice, typical
DEFAULT_CONNECTOR_DB = 0.40  # mated LC/SC connector pair, typical
DEFAULT_SPLITTER_EXCESS_DB = 1.5  # excess loss beyond ideal split
DEFAULT_SAFETY_MARGIN_DB = 3.0
DEFAULT_GROUP_INDEX = 1.468  # SMF @ 1550 nm


# ---------------------------------------------------------------------------
# Link loss budget
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LossBudget:
    fiber_db: float
    splices_db: float
    connectors_db: float
    splitter_db: float
    total_db: float


def link_loss_budget(
    length_km: float,
    wavelength_nm: int,
    splices: int = 0,
    connectors: int = 2,
    split_ratio: int = 1,
    atten_db_per_km: float | None = None,
    splice_db: float = DEFAULT_SPLICE_DB,
    connector_db: float = DEFAULT_CONNECTOR_DB,
    splitter_excess_db: float = DEFAULT_SPLITTER_EXCESS_DB,
) -> LossBudget:
    """Total link loss = fiber attenuation + splices + connectors + splitter.

    Args:
        length_km: fiber length in km (>= 0).
        wavelength_nm: 1310, 1550, or 1625 (pass atten_db_per_km for others).
        splices: fusion splice count (>= 0).
        connectors: mated connector pair count (>= 0).
        split_ratio: PON split ratio N (1 = no splitter; >= 1).
        atten_db_per_km: dB/km attenuation (looked up by wavelength if None).
        splice_db: dB per splice.
        connector_db: dB per mated connector pair.
        splitter_excess_db: excess dB beyond ideal 10*log10(N).
    """
    if length_km < 0 or splices < 0 or connectors < 0 or split_ratio < 1:
        raise ValueError("lengths and counts must be non-negative; split_ratio >= 1")
    if atten_db_per_km is None:
        if wavelength_nm not in DEFAULT_ATTEN_DB_PER_KM:
            raise ValueError(
                f"no default attenuation for {wavelength_nm} nm; pass atten_db_per_km"
            )
        atten_db_per_km = DEFAULT_ATTEN_DB_PER_KM[wavelength_nm]
    fiber = length_km * atten_db_per_km
    spl = splices * splice_db
    con = connectors * connector_db
    split = (
        0.0 if split_ratio == 1 else 10 * log10(split_ratio) + splitter_excess_db
    )
    return LossBudget(
        round(fiber, 3),
        round(spl, 3),
        round(con, 3),
        round(split, 3),
        round(fiber + spl + con + split, 3),
    )


# ---------------------------------------------------------------------------
# Power margin
# ---------------------------------------------------------------------------


def power_margin_db(
    tx_min_dbm: float,
    rx_sens_dbm: float,
    total_loss_db: float,
    safety_db: float = DEFAULT_SAFETY_MARGIN_DB,
) -> float:
    """Link margin = (Tx min power - Rx sensitivity) - total loss - safety margin.

    Positive margin = link meets budget with safety headroom.
    """
    if total_loss_db < 0:
        raise ValueError("total_loss_db must be non-negative")
    return round((tx_min_dbm - rx_sens_dbm) - total_loss_db - safety_db, 3)


# ---------------------------------------------------------------------------
# Maximum reach
# ---------------------------------------------------------------------------


def max_reach_km(
    tx_min_dbm: float,
    rx_sens_dbm: float,
    wavelength_nm: int,
    splices: int = 0,
    connectors: int = 2,
    safety_db: float = DEFAULT_SAFETY_MARGIN_DB,
    atten_db_per_km: float | None = None,
) -> float:
    """Maximum fiber length that still meets the power margin (fixed splices/connectors).

    Returns length in km; negative if margin cannot be met even at 0 km.
    """
    if atten_db_per_km is None:
        if wavelength_nm not in DEFAULT_ATTEN_DB_PER_KM:
            raise ValueError(
                f"no default attenuation for {wavelength_nm} nm; pass atten_db_per_km"
            )
        atten_db_per_km = DEFAULT_ATTEN_DB_PER_KM[wavelength_nm]
    fixed_loss = splices * DEFAULT_SPLICE_DB + connectors * DEFAULT_CONNECTOR_DB
    available = (tx_min_dbm - rx_sens_dbm) - safety_db - fixed_loss
    if available <= 0:
        return round(0.0, 3)
    return round(available / atten_db_per_km, 3)


# ---------------------------------------------------------------------------
# OTDR
# ---------------------------------------------------------------------------


def otdr_distance_m(round_trip_s: float, group_index: float = DEFAULT_GROUP_INDEX) -> float:
    """Distance = c * round_trip_time / (2 * group_index)."""
    if round_trip_s < 0 or group_index <= 1:
        raise ValueError("invalid time or group index")
    return round(C_M_PER_S * round_trip_s / (2 * group_index), 2)


def otdr_resolution_m(pulse_width_s: float, group_index: float = DEFAULT_GROUP_INDEX) -> float:
    """Two-point resolution ≈ c * pulse_width / (2 * group_index)."""
    if pulse_width_s < 0 or group_index <= 1:
        raise ValueError("invalid pulse width or group index")
    return round(C_M_PER_S * pulse_width_s / (2 * group_index), 2)


# ---------------------------------------------------------------------------
# Bidirectional splice loss (explains OTDR "gainers")
# ---------------------------------------------------------------------------


def bidirectional_splice_loss_db(a_to_b_db: float, b_to_a_db: float) -> float:
    """True splice loss = average of A→B and B→A readings.

    A negative one-way reading (a "gainer") comes from mode-field-diameter
    mismatch, not a real gain — averaging both directions gives the true loss.
    """
    return round((a_to_b_db + b_to_a_db) / 2, 3)


# ---------------------------------------------------------------------------
# PON splitter
# ---------------------------------------------------------------------------


def splitter_loss_db(split_ratio: int, excess_db: float = DEFAULT_SPLITTER_EXCESS_DB) -> float:
    """Ideal splitter loss = 10*log10(N) + excess loss.

    1:2 ≈ 3 dB, 1:4 ≈ 6 dB, 1:8 ≈ 9 dB, 1:16 ≈ 12 dB, 1:32 ≈ 15 dB, 1:64 ≈ 18 dB (ideal).
    """
    if split_ratio < 1:
        raise ValueError("split_ratio >= 1")
    return round(10 * log10(split_ratio) + excess_db, 3)


# ---------------------------------------------------------------------------
# DWDM channel spacing
# ---------------------------------------------------------------------------


def dwdm_channel_spacing_ghz(channel_spacing_ghz: float = 100.0) -> float:
    """DWDM channel spacing in GHz (typical 50 or 100 GHz grid)."""
    if channel_spacing_ghz <= 0:
        raise ValueError("channel_spacing_ghz must be positive")
    return round(channel_spacing_ghz, 2)


def dwdm_channel_wavelength_nm(channel_spacing_ghz: float, base_wavelength_nm: float = 1550.0) -> float:
    """Approximate wavelength for a channel offset from base by spacing GHz."""
    if channel_spacing_ghz <= 0:
        raise ValueError("channel_spacing_ghz must be positive")
    # Δλ ≈ λ² * Δf / c  (λ in m, Δf in Hz)
    lam_m = base_wavelength_nm * 1e-9
    delta_f_hz = channel_spacing_ghz * 1e9
    delta_lam_m = lam_m**2 * delta_f_hz / C_M_PER_S
    return round(base_wavelength_nm + delta_lam_m * 1e9, 3)


# ---------------------------------------------------------------------------
# dBm <-> mW
# ---------------------------------------------------------------------------


def dbm_to_mw(dbm: float) -> float:
    return 10 ** (dbm / 10)


def mw_to_dbm(mw: float) -> float:
    if mw <= 0:
        raise ValueError("power must be positive")
    return 10 * log10(mw)


# ---------------------------------------------------------------------------
# Chromatic dispersion (simplified)
# ---------------------------------------------------------------------------


def total_dispersion_ps(
    dispersion_coeff_ps_per_nm_km: float,
    distance_km: float,
    spectral_width_nm: float,
) -> float:
    """Total chromatic dispersion = D * L * Δλ (ps)."""
    if distance_km < 0 or spectral_width_nm < 0:
        raise ValueError("distance and spectral width must be non-negative")
    return round(dispersion_coeff_ps_per_nm_km * distance_km * spectral_width_nm, 3)
