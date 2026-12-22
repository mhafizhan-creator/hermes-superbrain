"""
Metrics Server for Hybrid AI Load Balancer
Exposes REST /metrics and WS /ws/live for real-time dashboard.
Run: python -m metrics_server
"""
import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional, Set
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# In-memory storage (single process, single instance)
MAX_HISTORY = 300  # 4 minutes at 800ms interval
TICK_INTERVAL_MS = 800


@dataclass
class LoadBalancerStats:
    local_calls: int = 0
    local_failures: int = 0
    local_total_latency_ms: float = 0.0
    local_total_tokens: int = 0
    local_total_cost_usd: float = 0.0
    cloud_calls: int = 0
    cloud_failures: int = 0
    cloud_total_latency_ms: float = 0.0
    cloud_total_tokens: int = 0
    cloud_total_cost_usd: float = 0.0
    circuit_breaker_failures: int = 0
    circuit_breaker_blocked_until: float = 0.0
    circuit_breaker_open: bool = False


@dataclass
class LiveTick:
    ts: int
    local_rps: float
    cloud_rps: float
    latency_ms: float
    cost_per_10k: float
    circuit_open: bool
    local_calls: int
    cloud_calls: int


# Global state
stats = LoadBalancerStats()
history: deque = deque(maxlen=MAX_HISTORY)
ws_clients: Set[WebSocket] = set()
last_tick_time = 0.0


def record_local_call(latency_ms: float, tokens: int = 0, success: bool = True, cost_usd: float = 0.0):
    stats.local_calls += 1
    if not success:
        stats.local_failures += 1
    stats.local_total_latency_ms += latency_ms
    stats.local_total_tokens += tokens
    stats.local_total_cost_usd += cost_usd


def record_cloud_call(latency_ms: float, tokens: int = 0, success: bool = True, cost_usd: float = 0.0):
    stats.cloud_calls += 1
    if not success:
        stats.cloud_failures += 1
    stats.cloud_total_latency_ms += latency_ms
    stats.cloud_total_tokens += tokens
    stats.cloud_total_cost_usd += cost_usd


def record_cloud_failure():
    stats.cloud_failures += 1
    stats.circuit_breaker_failures += 1
    if stats.circuit_breaker_failures >= 3:
        stats.circuit_breaker_open = True
        stats.circuit_breaker_blocked_until = time.time() + 60  # 60s cooldown


def check_circuit_breaker():
    if stats.circuit_breaker_open and time.time() > stats.circuit_breaker_blocked_until:
        stats.circuit_breaker_open = False
        stats.circuit_breaker_failures = 0


def compute_rps() -> tuple:
    """Compute approximate RPS from last 5 seconds of history"""
    now = time.time()
    cutoff = now - 5
    recent = [t for t in history if t.ts >= cutoff]
    if not recent:
        return 0.0, 0.0
    local = sum(t.local_calls for t in recent) / 5
    cloud = sum(t.cloud_calls for t in recent) / 5
    return local, cloud


def get_stats_snapshot() -> Dict[str, Any]:
    check_circuit_breaker()
    local_avg = stats.local_total_latency_ms / stats.local_calls if stats.local_calls else 0
    cloud_avg = stats.cloud_total_latency_ms / stats.cloud_calls if stats.cloud_calls else 0
    return {
        "ts": int(time.time() * 1000),
        "local": {
            "calls": stats.local_calls,
            "failures": stats.local_failures,
            "avg_latency_ms": round(local_avg, 2),
            "total_tokens": stats.local_total_tokens,
            "total_cost_usd": round(stats.local_total_cost_usd, 6),
            "rps": round(compute_rps()[0], 2)
        },
        "cloud": {
            "calls": stats.cloud_calls,
            "failures": stats.cloud_failures,
            "avg_latency_ms": round(cloud_avg, 2),
            "total_tokens": stats.cloud_total_tokens,
            "total_cost_usd": round(stats.cloud_total_cost_usd, 6),
            "rps": round(compute_rps()[1], 2)
        },
        "circuit_breaker": {
            "failures": stats.circuit_breaker_failures,
            "blocked_until": stats.circuit_breaker_blocked_until,
            "is_open": stats.circuit_breaker_open
        },
        "health": {
            "local": stats.local_calls > 0,
            "cloud": stats.cloud_calls > 0
        }
    }


def create_tick() -> LiveTick:
    check_circuit_breaker()
    local_rps, cloud_rps = compute_rps()
    local_avg = stats.local_total_latency_ms / stats.local_calls if stats.local_calls else 0
    cloud_avg = stats.cloud_total_latency_ms / stats.cloud_calls if stats.cloud_calls else 0
    latency_ms = (local_avg + cloud_avg) / 2 if (local_avg and cloud_avg) else (local_avg or cloud_avg)
    cost_per_10k = (stats.cloud_total_cost_usd / stats.cloud_total_tokens * 10000) if stats.cloud_total_tokens else 0
    return LiveTick(
        ts=int(time.time() * 1000),
        local_rps=round(local_rps, 2),
        cloud_rps=round(cloud_rps, 2),
        latency_ms=round(latency_ms, 2),
        cost_per_10k=round(cost_per_10k, 6),
        circuit_open=stats.circuit_breaker_open,
        local_calls=stats.local_calls,
        cloud_calls=stats.cloud_calls
    )


async def broadcast_tick():
    """Send latest tick to all connected WebSocket clients"""
    if not ws_clients:
        return
    tick = create_tick()
    tick_dict = {"type": "tick", **asdict(tick)}
    message = json.dumps(tick_dict)
    dead = set()
    for ws in ws_clients:
        try:
            await ws.send_text(message)
        except Exception:
            dead.add(ws)
    for ws in dead:
        ws_clients.discard(ws)


async def metrics_pusher():
    """Background task: push ticks to WS clients at fixed interval"""
    while True:
        await asyncio.sleep(TICK_INTERVAL_MS / 1000)
        await broadcast_tick()


# FastAPI app
app = FastAPI(title="HMS Load Balancer Metrics Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PushMetricsRequest(BaseModel):
    local_calls: int = 0
    local_failures: int = 0
    local_latency_ms: float = 0.0
    local_tokens: int = 0
    local_cost_usd: float = 0.0
    cloud_calls: int = 0
    cloud_failures: int = 0
    cloud_latency_ms: float = 0.0
    cloud_tokens: int = 0
    cloud_cost_usd: float = 0.0
    circuit_breaker_failures: int = 0
    circuit_breaker_open: bool = False


@app.post("/metrics/push")
async def push_metrics(req: PushMetricsRequest):
    """Load balancer calls this to report its stats"""
    for _ in range(req.local_calls):
        record_local_call(
            req.local_latency_ms / req.local_calls if req.local_calls else 0,
            int(req.local_tokens / req.local_calls) if req.local_calls else 0,
            True,
            req.local_cost_usd / req.local_calls if req.local_calls else 0,
        )
    for _ in range(req.local_failures):
        record_local_call(0, 0, False, 0)
    for _ in range(req.cloud_calls):
        record_cloud_call(
            req.cloud_latency_ms / req.cloud_calls if req.cloud_calls else 0,
            int(req.cloud_tokens / req.cloud_calls) if req.cloud_calls else 0,
            True,
            req.cloud_cost_usd / req.cloud_calls if req.cloud_calls else 0,
        )
    for _ in range(req.cloud_failures):
        record_cloud_call(0, 0, False, 0)
    stats.circuit_breaker_failures = req.circuit_breaker_failures
    stats.circuit_breaker_open = req.circuit_breaker_open
    return {"status": "ok"}


@app.get("/metrics")
async def get_metrics():
    return get_stats_snapshot()


@app.get("/health")
async def health():
    return {"status": "ok", "clients": len(ws_clients)}


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    ws_clients.add(ws)
    try:
        # Send initial snapshot
        await ws.send_text(json.dumps({"type": "snapshot", **get_stats_snapshot()}))
        # Keep alive
        while True:
            await asyncio.sleep(30)
            await ws.send_text(json.dumps({"type": "ping"}))
    except WebSocketDisconnect:
        pass
    finally:
        ws_clients.discard(ws)


@app.on_event("startup")
async def startup():
    asyncio.create_task(metrics_pusher())


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8766, log_level="info")