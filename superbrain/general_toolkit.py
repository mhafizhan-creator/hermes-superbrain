# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Deterministic general-purpose calculators.

Pure Python, no external deps. Works for any domain — math, unit conversion,
date/time, finance, and statistics. Each function validates its arguments and
raises ValueError on bad input, so the reasoning loop can reject and re-ask once.

These are the default general tools for FreeReasoningBrain. Domain-specific
calculators (e.g. fiber) live in their own modules and can be added alongside.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MathResult:
    operation: str
    a: float
    b: float | None
    result: float


@dataclass(frozen=True)
class ConversionResult:
    from_unit: str
    to_unit: str
    value: float
    result: float


@dataclass(frozen=True)
class DateResult:
    operation: str
    input: str
    result: str


@dataclass(frozen=True)
class FinanceResult:
    operation: str
    principal: float
    rate: float
    periods: int
    result: float


@dataclass(frozen=True)
class StatsResult:
    operation: str
    values: tuple[float, ...]
    result: float


# ---------------------------------------------------------------------------
# Basic arithmetic
# ---------------------------------------------------------------------------

def add(a: float, b: float) -> float:
    """Add two numbers: a + b."""
    return round(a + b, 10)


def subtract(a: float, b: float) -> float:
    """Subtract: a - b."""
    return round(a - b, 10)


def multiply(a: float, b: float) -> float:
    """Multiply: a * b."""
    return round(a * b, 10)


def divide(a: float, b: float) -> float:
    """Divide: a / b. Raises ValueError if b is zero."""
    if b == 0:
        raise ValueError("division by zero")
    return round(a / b, 10)


def power(a: float, b: float) -> float:
    """Raise a to the power of b: a ** b."""
    return round(a ** b, 10)


def sqrt(x: float) -> float:
    """Square root of x. Raises ValueError if x is negative."""
    if x < 0:
        raise ValueError("cannot take square root of negative number")
    return round(math.sqrt(x), 10)


def percentage(part: float, whole: float) -> float:
    """What percentage is `part` of `whole`: (part / whole) * 100."""
    if whole == 0:
        raise ValueError("whole cannot be zero")
    return round((part / whole) * 100, 4)


def percentage_of(percent: float, whole: float) -> float:
    """What is `percent` percent of `whole`: (percent / 100) * whole."""
    return round((percent / 100) * whole, 10)


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

_DISTANCE_M = {
    "mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
    "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344,
}

_WEIGHT_KG = {
    "mg": 0.000001, "g": 0.001, "kg": 1.0, "t": 1000.0,
    "oz": 0.0283495231, "lb": 0.45359237, "stone": 6.35029318,
}


def convert_distance(value: float, from_unit: str, to_unit: str) -> float:
    """Convert between distance units: mm, cm, m, km, in, ft, yd, mi."""
    fu = from_unit.lower()
    tu = to_unit.lower()
    if fu not in _DISTANCE_M or tu not in _DISTANCE_M:
        raise ValueError(f"unknown distance unit: {from_unit} or {to_unit}")
    meters = value * _DISTANCE_M[fu]
    return round(meters / _DISTANCE_M[tu], 10)


def convert_weight(value: float, from_unit: str, to_unit: str) -> float:
    """Convert between weight units: mg, g, kg, t, oz, lb, stone."""
    fu = from_unit.lower()
    tu = to_unit.lower()
    if fu not in _WEIGHT_KG or tu not in _WEIGHT_KG:
        raise ValueError(f"unknown weight unit: {from_unit} or {to_unit}")
    kg = value * _WEIGHT_KG[fu]
    return round(kg / _WEIGHT_KG[tu], 10)


def convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    """Convert between temperature units: C, F, K."""
    fu = from_unit.upper()
    tu = to_unit.upper()
    valid = {"C", "F", "K"}
    if fu not in valid or tu not in valid:
        raise ValueError(f"unknown temperature unit: {from_unit} or {to_unit}")
    # Convert to Celsius first
    if fu == "C":
        c = value
    elif fu == "F":
        c = (value - 32) * 5 / 9
    else:  # K
        c = value - 273.15
    # Convert from Celsius to target
    if tu == "C":
        result = c
    elif tu == "F":
        result = c * 9 / 5 + 32
    else:  # K
        result = c + 273.15
    return round(result, 4)


# ---------------------------------------------------------------------------
# Date / time
# ---------------------------------------------------------------------------

def days_between(date1: str, date2: str) -> int:
    """Absolute days between two ISO dates (YYYY-MM-DD)."""
    d1 = date.fromisoformat(date1)
    d2 = date.fromisoformat(date2)
    return abs((d2 - d1).days)


def date_add(date_str: str, days: int) -> str:
    """Add (or subtract) days to an ISO date. Returns ISO date string."""
    d = date.fromisoformat(date_str)
    return (d + timedelta(days=days)).isoformat()


def day_of_week(date_str: str) -> str:
    """Return the day name for an ISO date."""
    d = date.fromisoformat(date_str)
    return d.strftime("%A")


# ---------------------------------------------------------------------------
# Finance
# ---------------------------------------------------------------------------

def compound_interest(principal: float, annual_rate: float,
                      years: float, compounding_per_year: int = 1) -> float:
    """Future value = P * (1 + r/n)^(n*t)."""
    if principal < 0 or annual_rate < 0 or years < 0 or compounding_per_year < 1:
        raise ValueError("inputs must be non-negative; compounding_per_year >= 1")
    return round(principal * (1 + annual_rate / compounding_per_year) ** (compounding_per_year * years), 2)


def loan_payment(principal: float, annual_rate: float, years: float) -> float:
    """Monthly payment for a fixed-rate loan."""
    if principal <= 0 or annual_rate < 0 or years <= 0:
        raise ValueError("principal and years must be positive; rate non-negative")
    r = annual_rate / 12
    n = years * 12
    if r == 0:
        return round(principal / n, 2)
    return round(principal * r * (1 + r) ** n / ((1 + r) ** n - 1), 2)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def mean(values: list[float]) -> float:
    """Arithmetic mean."""
    if not values:
        raise ValueError("values cannot be empty")
    return round(sum(values) / len(values), 6)


def median(values: list[float]) -> float:
    """Median of a list of numbers."""
    if not values:
        raise ValueError("values cannot be empty")
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return round(s[mid], 6)
    return round((s[mid - 1] + s[mid]) / 2, 6)


def stdev(values: list[float]) -> float:
    """Sample standard deviation."""
    if len(values) < 2:
        raise ValueError("need at least 2 values")
    m = sum(values) / len(values)
    var = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return round(math.sqrt(var), 6)


# ---------------------------------------------------------------------------
# Tool schemas + call dispatcher (for LM Studio tool use)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers: a + b.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "subtract",
            "description": "Subtract two numbers: a - b.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number (minuend)"},
                    "b": {"type": "number", "description": "Second number (subtrahend)"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two numbers: a * b.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "divide",
            "description": "Divide: a / b. Errors if b is zero.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "Dividend"},
                    "b": {"type": "number", "description": "Divisor (must not be zero)"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "power",
            "description": "Raise a to the power of b: a ** b.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "Base"},
                    "b": {"type": "number", "description": "Exponent"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sqrt",
            "description": "Square root of x. Errors if x is negative.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Number (must be >= 0)"},
                },
                "required": ["x"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "percentage",
            "description": "What percentage is `part` of `whole`: (part / whole) * 100.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part": {"type": "number", "description": "Part value"},
                    "whole": {"type": "number", "description": "Whole value (must not be zero)"},
                },
                "required": ["part", "whole"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "percentage_of",
            "description": "What is `percent` percent of `whole`: (percent / 100) * whole.",
            "parameters": {
                "type": "object",
                "properties": {
                    "percent": {"type": "number", "description": "Percentage value"},
                    "whole": {"type": "number", "description": "Whole value"},
                },
                "required": ["percent", "whole"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_distance",
            "description": "Convert between distance units: mm, cm, m, km, in, ft, yd, mi.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Value to convert"},
                    "from_unit": {"type": "string", "description": "Source unit (e.g. m, km, ft, mi)"},
                    "to_unit": {"type": "string", "description": "Target unit (e.g. m, km, ft, mi)"},
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_weight",
            "description": "Convert between weight units: mg, g, kg, t, oz, lb, stone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Value to convert"},
                    "from_unit": {"type": "string", "description": "Source unit (e.g. g, kg, lb)"},
                    "to_unit": {"type": "string", "description": "Target unit (e.g. g, kg, lb)"},
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_temperature",
            "description": "Convert between temperature units: C, F, K.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Temperature value"},
                    "from_unit": {"type": "string", "description": "Source unit (C, F, or K)"},
                    "to_unit": {"type": "string", "description": "Target unit (C, F, or K)"},
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "days_between",
            "description": "Absolute days between two ISO dates (YYYY-MM-DD).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date1": {"type": "string", "description": "First date (YYYY-MM-DD)"},
                    "date2": {"type": "string", "description": "Second date (YYYY-MM-DD)"},
                },
                "required": ["date1", "date2"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "date_add",
            "description": "Add (or subtract) days to an ISO date. Returns ISO date string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {"type": "string", "description": "Base date (YYYY-MM-DD)"},
                    "days": {"type": "integer", "description": "Days to add (negative to subtract)"},
                },
                "required": ["date_str", "days"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "day_of_week",
            "description": "Return the day name for an ISO date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {"type": "string", "description": "Date (YYYY-MM-DD)"},
                },
                "required": ["date_str"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compound_interest",
            "description": "Future value = P * (1 + r/n)^(n*t).",
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {"type": "number", "description": "Initial principal"},
                    "annual_rate": {"type": "number", "description": "Annual interest rate as decimal (e.g. 0.05 for 5%)"},
                    "years": {"type": "number", "description": "Number of years"},
                    "compounding_per_year": {"type": "integer", "description": "Compounding frequency per year, default 1", "default": 1},
                },
                "required": ["principal", "annual_rate", "years"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "loan_payment",
            "description": "Monthly payment for a fixed-rate loan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {"type": "number", "description": "Loan principal"},
                    "annual_rate": {"type": "number", "description": "Annual interest rate as decimal"},
                    "years": {"type": "number", "description": "Loan term in years"},
                },
                "required": ["principal", "annual_rate", "years"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mean",
            "description": "Arithmetic mean of a list of numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "values": {"type": "array", "items": {"type": "number"}, "description": "List of numbers"},
                },
                "required": ["values"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "median",
            "description": "Median of a list of numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "values": {"type": "array", "items": {"type": "number"}, "description": "List of numbers"},
                },
                "required": ["values"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stdev",
            "description": "Sample standard deviation of a list of numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "values": {"type": "array", "items": {"type": "number"}, "description": "List of numbers"},
                },
                "required": ["values"],
                "additionalProperties": False,
            },
        },
    },
]


_TOOL_FUNCS: dict[str, Callable] = {
    "add": add,
    "subtract": subtract,
    "multiply": multiply,
    "divide": divide,
    "power": power,
    "sqrt": sqrt,
    "percentage": percentage,
    "percentage_of": percentage_of,
    "convert_distance": convert_distance,
    "convert_weight": convert_weight,
    "convert_temperature": convert_temperature,
    "days_between": days_between,
    "date_add": date_add,
    "day_of_week": day_of_week,
    "compound_interest": compound_interest,
    "loan_payment": loan_payment,
    "mean": mean,
    "median": median,
    "stdev": stdev,
}


def call_tool(name: str, args: dict) -> dict:
    """Run a general tool by name with validated args.

    Never raises — returns {"ok": True, "result": ...} or
    {"ok": False, "error": str} so the error can go back to the model
    for one retry.
    """
    if name not in _TOOL_FUNCS:
        return {"ok": False, "error": f"unknown tool: {name}"}
    try:
        result = _TOOL_FUNCS[name](**args)
        # Convert dataclasses to dicts for JSON serialization
        if hasattr(result, "__dataclass_fields__"):
            from dataclasses import asdict
            result = asdict(result)
        return {"ok": True, "result": result}
    except TypeError as exc:
        return {"ok": False, "error": f"bad arguments for {name}: {exc}"}
    except ValueError as exc:
        return {"ok": False, "error": f"invalid input for {name}: {exc}"}
    except Exception as exc:  # noqa: BLE001 — never let a tool crash the loop
        return {"ok": False, "error": f"{name} failed: {exc}"}


def check_claimed_value(
    tool_name: str,
    tool_args: dict,
    claimed_value: float | str,
    tolerance: float = 0.01,
) -> dict:
    """Recompute a tool result and compare with a number the model claimed.

    Returns {"passed": bool, "computed": ..., "claimed": ..., "tolerance": ...}.
    passed is None when the value couldn't be checked (Unverified — never a pass).
    """
    out = call_tool(tool_name, tool_args)
    if not out["ok"]:
        return {"passed": None, "computed": None, "claimed": claimed_value,
                "tolerance": tolerance, "error": out["error"]}

    computed = out["result"]
    # Extract a numeric value from computed
    if isinstance(computed, dict):
        # Look for a result-like field
        for key in ("result", "value", "future_value", "monthly_payment"):
            if key in computed and isinstance(computed[key], (int, float)):
                computed_num = float(computed[key])
                break
        else:
            # Try any numeric value in the dict
            nums = [float(v) for v in computed.values() if isinstance(v, (int, float))]
            computed_num = nums[0] if nums else None
    elif isinstance(computed, (int, float)):
        computed_num = float(computed)
    else:
        computed_num = None

    if computed_num is None:
        return {"passed": None, "computed": computed, "claimed": claimed_value,
                "tolerance": tolerance, "error": "cannot extract numeric value"}

    try:
        claimed_num = float(claimed_value)
    except (TypeError, ValueError):
        return {"passed": None, "computed": computed_num, "claimed": claimed_value,
                "tolerance": tolerance, "error": "claimed value is not numeric"}

    abs_tol = max(tolerance, abs(computed_num) * tolerance)
    passed = abs(computed_num - claimed_num) <= abs_tol
    return {"passed": passed, "computed": computed_num, "claimed": claimed_num,
            "tolerance": abs_tol}


# ---------------------------------------------------------------------------
# Limits-based pass/fail checking (v1.1: #2)
# ---------------------------------------------------------------------------

DEFAULT_LIMITS_PATH = os.path.expanduser("~/.config/superbrain/limits.yaml")


def _load_limits(path: str | None = None) -> dict[str, dict]:
    """Load limits from a YAML file.

    Expected format:
        splice_loss_db:        {max: 0.15, source: "Splice acceptance SOP §2"}
        connector_loss_db:     {max: 0.50, source: "Project spec, section 4"}
        link_margin_db:        {min: 3.0,  source: "Design guideline"}

    Returns {} if file missing or yaml unavailable — fail closed.
    """
    config_path = path or DEFAULT_LIMITS_PATH
    if not os.path.isfile(config_path):
        return {}
    try:
        import yaml  # type: ignore
    except ImportError:
        return {}
    try:
        with open(config_path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def check_against_limit(name: str, value: float,
                        limits_path: str | None = None) -> dict:
    """Check a numeric value against a named limit in limits.yaml.

    Returns:
        {\"ok\": bool, \"name\": str, \"value\": float,
         \"limit\": {\"max\":.. or \"min\":..}, \"verdict\": \"PASS\"|\"FAIL\",
         \"by\": float (how much over/under), \"source\": str}

    Unknown limit name returns ok=False with a clear error listing known names.
    """
    limits = _load_limits(limits_path)
    if name not in limits:
        known = ", ".join(sorted(limits.keys())) if limits else "(none configured)"
        return {
            "ok": False, "name": name, "value": value,
            "error": f"unknown limit '{name}'. Known limits: {known}",
        }

    spec = limits[name]
    limit_max = spec.get("max")
    limit_min = spec.get("min")
    source = spec.get("source", "")

    verdict = "PASS"
    by = 0.0

    if limit_max is not None and value > limit_max:
        verdict = "FAIL"
        by = value - limit_max
    elif limit_min is not None and value < limit_min:
        verdict = "FAIL"
        by = limit_min - value

    return {
        "ok": True, "name": name, "value": value,
        "limit": {k: v for k, v in (("max", limit_max), ("min", limit_min))
                  if v is not None},
        "verdict": verdict, "by": round(by, 6), "source": source,
    }


# Tool schema for check_against_limit
CHECK_AGAINST_LIMIT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "check_against_limit",
        "description": "Check a numeric value against a named acceptance limit in limits.yaml. Returns PASS/FAIL verdict with the source citation.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the limit (e.g. splice_loss_db, connector_loss_db)"},
                "value": {"type": "number", "description": "Measured/computed value to check"},
                "limits_path": {"type": "string", "description": "Path to limits.yaml (optional, uses default)"},
            },
            "required": ["name", "value"],
            "additionalProperties": False,
        },
    },
}

# Extend TOOL_SCHEMAS and _TOOL_FUNCS with check_against_limit
TOOL_SCHEMAS.append(CHECK_AGAINST_LIMIT_SCHEMA)
_TOOL_FUNCS["check_against_limit"] = check_against_limit
