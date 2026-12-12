"""Hermes Hybrid AI Load Balancer — Metrics Server.
Serves /metrics (REST) and /ws/live (WebSocket) for real-time dashboard.
Run: python -m metrics_server [--port 8081] [--host 127.0.0.1]
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    import uvicorn
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse, HTMLResponse
except ImportError:  # pragma: no cover - fastapi not installed yet
    uvicorn = None
    FastAPI = None  # type: ignore

log = logging.getLogger("metrics_server")


class MetricsStore:
    """Thread-safe rolling store of metrics snapshots."""

    def __init__(self, maxlen: int = 300) -> None:
        self._lock = asyncio.Lock()
        self._snapshots: deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self._latest: Dict[str, Any] = {}

    async def push(self, snapshot: Dict[str, Any]) -> None:
        async with self._lock:
            snapshot["ts"] = time.time()
            self._latest = snapshot
            self._snapshots.append(snapshot.copy())

    async def latest(self) -> Dict[str, Any]:
        async with self._lock:
            return dict(self._latest)

    async def history(self, n: int = 60) -> List[Dict[str, Any]]:
        async with self._lock:
            return [dict(s) for s in list(self._snapshots)[-n:]]


store = MetricsStore(maxlen=300)

if FastAPI is not None:
    app = FastAPI(title="HMS Load Balancer Metrics Server")

    @app.get("/metrics", response_model=Dict[str, Any])
    async def get_metrics() -> JSONResponse:
        return JSONResponse(content=await store.latest())

    @app.get("/metrics/history")
    async def get_history(n: int = 60) -> JSONResponse:
        return JSONResponse(content=await store.history(n=n))

    @app.post("/metrics/push")
    async def push_metrics(payload: Dict[str, Any]) -> JSONResponse:
        """Receive metrics push from load balancer plugin."""
        snapshot = {
            "local_calls": payload.get("local_calls", 0),
            "local_failures": payload.get("local_failures", 0),
            "local_latency_ms": payload.get("local_latency_ms", 0),
            "local_tokens": payload.get("local_tokens", 0),
            "local_cost_usd": payload.get("local_cost_usd", 0.0),
            "cloud_calls": payload.get("cloud_calls", 0),
            "cloud_failures": payload.get("cloud_failures", 0),
            "cloud_latency_ms": payload.get("cloud_latency_ms", 0),
            "cloud_tokens": payload.get("cloud_tokens", 0),
            "cloud_cost_usd": payload.get("cloud_cost_usd", 0.0),
            "circuit_breaker_failures": payload.get("circuit_breaker_failures", 0),
            "circuit_breaker_open": payload.get("circuit_breaker_open", False),
        }
        await store.push(snapshot)
        return JSONResponse(content={"ok": True})

    @app.get("/health")
    async def health() -> JSONResponse:
        latest = await store.latest()
        return JSONResponse(content={"status": "ok", "ts": time.time(), "last_metric_ts": latest.get("ts", 0)})

    @app.get("/", response_class=HTMLResponse)
    async def dashboard_root() -> HTMLResponse:
        """Serve the real-time load balancer dashboard."""
        dashboard_path = Path(__file__).resolve().parent / "dashboards" / "index.html"
        return HTMLResponse(content=dashboard_path.read_text(encoding="utf-8"))

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                latest = await store.latest()
                await ws.send_json(latest)
                await asyncio.sleep(0.8)  # ~800 ms cadence
        except WebSocketDisconnect:
            pass


def run_server(port: int = 8081, host: str = "127.0.0.1") -> None:
    if uvicorn is None:
        raise RuntimeError("fastapi/uvicorn not installed. pip install fastapi uvicorn")
    log.info("Starting metrics server on %s:%d", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    run_server(port=args.port, host=args.host)
