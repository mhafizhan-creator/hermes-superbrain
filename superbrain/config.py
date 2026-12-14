# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Config file loading for superbrain.

Reads ``~/.config/superbrain/config.yaml`` (YAML) and merges with
CLI-provided values. CLI flags always win over config file values.
"""

from __future__ import annotations

import os
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - yaml is optional but recommended
    yaml = None


DEFAULT_CONFIG_PATH = os.path.expanduser("~/.config/superbrain/config.yaml")


def load_config(path: str | None = None) -> dict[str, Any]:
    """Load config from YAML file.

    Returns an empty dict if the file doesn't exist, yaml is not installed,
    or the file is unreadable. Never raises — fail closed.
    """
    config_path = path or DEFAULT_CONFIG_PATH
    if not os.path.isfile(config_path):
        return {}
    if yaml is None:
        return {}
    try:
        with open(config_path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def merge_config(config: dict[str, Any], cli_args: dict[str, Any]) -> dict[str, Any]:
    """Merge config file values with CLI args. CLI args (non-None) win."""
    merged = dict(config)
    for key, value in cli_args.items():
        if value is not None:
            merged[key] = value
    return merged
