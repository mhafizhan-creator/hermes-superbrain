# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the general-purpose toolkit."""

from __future__ import annotations

import pytest

from superbrain.general_toolkit import (
    add, subtract, multiply, divide, power, sqrt, percentage, percentage_of,
    convert_distance, convert_weight, convert_temperature,
    days_between, date_add, day_of_week,
    compound_interest, loan_payment,
    mean, median, stdev,
    call_tool, check_claimed_value, TOOL_SCHEMAS,
    check_against_limit,
)


# --- basic arithmetic -------------------------------------------------------

@pytest.mark.parametrize("a,b,expected", [
    (5, 3, 8), (0, 0, 0), (-2, 3, 1), (2.5, 3.5, 6.0),
])
def test_add(a, b, expected):
    assert add(a, b) == expected


@pytest.mark.parametrize("a,b,expected", [
    (5, 3, 2), (0, 0, 0), (-2, 3, -5), (10.5, 4.5, 6.0),
])
def test_subtract(a, b, expected):
    assert subtract(a, b) == expected


@pytest.mark.parametrize("a,b,expected", [
    (5, 3, 15), (0, 100, 0), (-2, 3, -6), (2.5, 4, 10.0),
])
def test_multiply(a, b, expected):
    assert multiply(a, b) == expected


@pytest.mark.parametrize("a,b,expected", [
    (10, 2, 5), (0, 5, 0), (-6, 3, -2), (7.5, 2.5, 3.0),
])
def test_divide(a, b, expected):
    assert divide(a, b) == expected


def test_divide_by_zero():
    with pytest.raises(ValueError, match="division by zero"):
        divide(5, 0)


@pytest.mark.parametrize("a,b,expected", [
    (2, 3, 8), (5, 0, 1), (4, 0.5, 2), (9, 2, 81),
])
def test_power(a, b, expected):
    assert power(a, b) == expected


@pytest.mark.parametrize("x,expected", [
    (4, 2), (0, 0), (9, 3), (2.25, 1.5),
])
def test_sqrt(x, expected):
    assert sqrt(x) == expected


def test_sqrt_negative():
    with pytest.raises(ValueError, match="negative"):
        sqrt(-1)


# --- percentage ------------------------------------------------------------

@pytest.mark.parametrize("part,whole,expected", [
    (25, 100, 25.0), (50, 200, 25.0), (1, 3, 33.3333),
])
def test_percentage(part, whole, expected):
    assert percentage(part, whole) == expected


def test_percentage_zero_whole():
    with pytest.raises(ValueError, match="zero"):
        percentage(5, 0)


@pytest.mark.parametrize("percent,whole,expected", [
    (10, 200, 20.0), (50, 100, 50.0), (0, 50, 0.0),
])
def test_percentage_of(percent, whole, expected):
    assert percentage_of(percent, whole) == expected


# --- unit conversion -------------------------------------------------------

@pytest.mark.parametrize("value,fu,tu,expected", [
    (1, "m", "km", 0.001),
    (1000, "m", "km", 1.0),
    (1, "km", "m", 1000.0),
    (1, "ft", "in", 12.0),
    (1, "mi", "km", 1.609344),
])
def test_convert_distance(value, fu, tu, expected):
    assert convert_distance(value, fu, tu) == expected


def test_convert_distance_unknown_unit():
    with pytest.raises(ValueError, match="unknown"):
        convert_distance(1, "furlong", "m")


@pytest.mark.parametrize("value,fu,tu,expected", [
    (1, "kg", "g", 1000.0),
    (1000, "g", "kg", 1.0),
    (1, "lb", "kg", 0.45359237),
])
def test_convert_weight(value, fu, tu, expected):
    assert convert_weight(value, fu, tu) == expected


@pytest.mark.parametrize("value,fu,tu,expected", [
    (0, "C", "F", 32.0),
    (100, "C", "F", 212.0),
    (32, "F", "C", 0.0),
    (0, "C", "K", 273.15),
    (273.15, "K", "C", 0.0),
])
def test_convert_temperature(value, fu, tu, expected):
    assert convert_temperature(value, fu, tu) == expected


def test_convert_temperature_unknown_unit():
    with pytest.raises(ValueError, match="unknown"):
        convert_temperature(0, "X", "C")


# --- date / time ----------------------------------------------------------

def test_days_between():
    assert days_between("2026-01-01", "2026-12-31") == 364
    assert days_between("2026-06-15", "2026-06-15") == 0


def test_date_add():
    assert date_add("2026-01-01", 30) == "2026-01-31"
    assert date_add("2026-01-31", -30) == "2026-01-01"


def test_day_of_week():
    # 2026-01-01 is a Thursday
    assert day_of_week("2026-01-01") == "Thursday"


# --- finance --------------------------------------------------------------

def test_compound_interest():
    # 1000 at 5% for 10 years, annual compounding
    result = compound_interest(1000, 0.05, 10, 1)
    assert abs(result - 1628.89) < 0.01


def test_loan_payment():
    # 200000 at 5% for 30 years -> ~1073.64
    result = loan_payment(200000, 0.05, 30)
    assert abs(result - 1073.64) < 0.01


# --- statistics -----------------------------------------------------------

def test_mean():
    assert mean([1, 2, 3, 4, 5]) == 3.0


def test_median_odd():
    assert median([1, 3, 5]) == 3.0


def test_median_even():
    assert median([1, 2, 3, 4]) == 2.5


def test_stdev():
    # Sample stdev of [2,4,4,4,5,5,7,9] is ~2.138
    assert abs(stdev([2, 4, 4, 4, 5, 5, 7, 9]) - 2.138) < 0.01


def test_stats_empty():
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(ValueError):
        median([])
    with pytest.raises(ValueError):
        stdev([1])


# --- call_tool dispatcher --------------------------------------------------

def test_call_tool_ok():
    out = call_tool("add", {"a": 5, "b": 3})
    assert out["ok"] is True
    assert out["result"] == 8


def test_call_tool_unknown():
    out = call_tool("nonexistent", {})
    assert out["ok"] is False
    assert "unknown tool" in out["error"]


def test_call_tool_bad_args():
    out = call_tool("divide", {"a": 10})  # missing b
    assert out["ok"] is False
    assert "bad arguments" in out["error"]


def test_tool_schemas_count():
    assert len(TOOL_SCHEMAS) >= 15
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    expected = {"add", "subtract", "multiply", "divide", "power", "sqrt",
                "percentage", "percentage_of", "convert_distance", "convert_weight",
                "convert_temperature", "days_between", "date_add", "day_of_week",
                "compound_interest", "loan_payment", "mean", "median", "stdev"}
    assert expected.issubset(names)


# --- check_claimed_value --------------------------------------------------

def test_check_claimed_value_pass():
    result = check_claimed_value("add", {"a": 5, "b": 3}, 8)
    assert result["passed"] is True
    assert result["computed"] == 8


def test_check_claimed_value_fail():
    result = check_claimed_value("add", {"a": 5, "b": 3}, 10)
    assert result["passed"] is False
    assert result["computed"] == 8


def test_check_claimed_value_unknown_tool():
    result = check_claimed_value("nonexistent", {}, 5)
    assert result["passed"] is None


# --- check_against_limit -----------------------------------------------------

def test_check_against_limit_pass_max():
    result = check_against_limit("splice_loss_db", 0.10)
    assert result["ok"] is True
    assert result["verdict"] == "PASS"
    assert result["source"] == "Splice acceptance SOP §2"


def test_check_against_limit_fail_max():
    result = check_against_limit("splice_loss_db", 0.20)
    assert result["ok"] is True
    assert result["verdict"] == "FAIL"
    assert result["by"] == 0.05


def test_check_against_limit_pass_min():
    result = check_against_limit("link_margin_db", 3.5)
    assert result["ok"] is True
    assert result["verdict"] == "PASS"


def test_check_against_limit_fail_min():
    result = check_against_limit("link_margin_db", 2.0)
    assert result["ok"] is True
    assert result["verdict"] == "FAIL"
    assert result["by"] == 1.0


def test_check_against_limit_unknown_name():
    result = check_against_limit("nonexistent_limit", 5.0)
    assert result["ok"] is False
    assert "unknown limit" in result["error"]
