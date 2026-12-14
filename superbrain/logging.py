# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Structured JSON logging for superbrain.

All log output is JSON on stdout so it can be ingested by
Fluentd, Vector, Loki, or CloudWatch Logs.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from typing import Any


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log record."""

    def format(self, record: logging.LogRecord) -> str:
        log_record: dict[str, Any] = {
            "ts": time.time(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            log_record["exc_info"] = self.formatException(record.exc_info)
        # Include extra fields passed via logger.info(msg, extra={...})
        for key, value in record.__dict__.items():
            if key not in (
                "name",
                "msg",
                "args",
                "levelname",
                "levelno",
                "pathname",
                "filename",
                "module",
                "lineno",
                "funcName",
                "created",
                "msecs",
                "relativeCreated",
                "thread",
                "threadName",
                "processName",
                "process",
                "getMessage",
                "exc_info",
                "exc_text",
                "stack_info",
                "created",
            ):
                log_record[key] = value
        return json.dumps(log_record, ensure_ascii=False)


class RequestIdFilter(logging.Filter):
    """Attach a request_id to every log record within a request context."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = getattr(_request_ctx, "id", "-")
        return True


_request_ctx: dict[str, str] = {}


def set_request_id(request_id: str) -> None:
    _request_ctx["id"] = request_id


def clear_request_id() -> None:
    _request_ctx.pop("id", None)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.addFilter(RequestIdFilter())
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def request_id() -> str:
    return str(uuid.uuid4())
