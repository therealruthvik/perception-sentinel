"""
chaos/proxy.py — Fault-injection WebSocket proxy for perception-sentinel.

Sits between watchdog and the perception pipeline. Intercepts detection
messages and applies configurable faults to exercise the SLO breach →
Nemotron fallback → control path without touching the GPU.

           watchdog
              │ ws://localhost:9100/ws/detections
         ┌────▼───────┐  upstream WS   ┌────────────────────┐
         │ chaos proxy│ ◄─────────────► │ perception (Modal) │
         └────────────┘                 └────────────────────┘
              │ HTTP
         POST /inject  DELETE /inject  GET /status

Fault types:
    blackout       Drop ALL frames for duration_s (complete sensor failure)
    frame_drop     Drop intensity*100 % of frames randomly
    latency_spike  Add intensity ms of delay to every frame
    corrupt_frame  Replace intensity*100 % of frames with invalid JSON
    p99_inflation  Rewrite p99_ms → 40 + intensity*100 ms, slo_ok → False

Config (env vars):
    UPSTREAM_WS_URL   wss://<perception-modal-url>/ws/detections
    PORT              9100

Run:
    pip install fastapi uvicorn websockets httpx prometheus-client
    UPSTREAM_WS_URL=wss://... python -m chaos.proxy

Wire watchdog to proxy instead of perception:
    PERCEPTION_WS_URL=ws://localhost:9100/ws/detections python -m watchdog.monitor
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import random
import time
from dataclasses import dataclass, field
from enum import Enum

import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketDisconnect

UPSTREAM_WS_URL = os.getenv(
    "UPSTREAM_WS_URL",
    "wss://therealruthvik--perception-sentinel-perception-serve.modal.run/ws/detections",
)
PORT = int(os.getenv("CHAOS_PORT", "9100"))

SLO_MS = 40.0


# ── Fault types ───────────────────────────────────────────────────────────────

class FaultType(str, Enum):
    blackout      = "blackout"       # drop all frames
    frame_drop    = "frame_drop"     # drop intensity fraction of frames
    latency_spike = "latency_spike"  # add intensity ms delay per frame
    corrupt_frame = "corrupt_frame"  # corrupt intensity fraction of frames
    p99_inflation = "p99_inflation"  # inflate p99_ms, set slo_ok=False


@dataclass
class ActiveFault:
    fault_type: FaultType
    intensity: float    # semantics vary by fault type (see FaultType docstring)
    duration_s: float
    started_at: float = field(default_factory=time.time)

    @property
    def active(self) -> bool:
        return time.time() - self.started_at < self.duration_s

    @property
    def elapsed_s(self) -> float:
        return time.time() - self.started_at

    @property
    def remaining_s(self) -> float:
        return max(0.0, self.duration_s - self.elapsed_s)

    def to_dict(self) -> dict:
        return {
            "fault_type": self.fault_type,
            "intensity": self.intensity,
            "duration_s": self.duration_s,
            "elapsed_s": round(self.elapsed_s, 1),
            "remaining_s": round(self.remaining_s, 1),
            "active": self.active,
        }


# ── Prometheus metrics ────────────────────────────────────────────────────────

_upstream_total    = Counter("chaos_frames_upstream_total",   "Frames received from perception")
_forwarded_total   = Counter("chaos_frames_forwarded_total",  "Frames forwarded to downstream clients")
_dropped_total     = Counter("chaos_frames_dropped_total",    "Frames dropped by fault injection")
_corrupted_total   = Counter("chaos_frames_corrupted_total",  "Corrupt frames injected")
_fault_active_g    = Gauge("chaos_fault_active",              "1 when a fault is active",        ["fault_type"])
_subscribers_g     = Gauge("chaos_subscribers",               "Current downstream WS subscribers")
_upstream_conn_g   = Gauge("chaos_upstream_connected",        "1 if upstream perception WS is connected")
_injected_lat_g    = Gauge("chaos_injected_latency_ms",       "Current injected latency (ms)")
_inflated_p99_g    = Gauge("chaos_inflated_p99_ms",           "Current inflated p99 being sent downstream (ms)")

for _ft in FaultType:
    _fault_active_g.labels(fault_type=_ft.value).set(0)


# ── Shared state ──────────────────────────────────────────────────────────────

_fault:       ActiveFault | None        = None
_subscribers: list[asyncio.Queue]       = []
_upstream_connected: bool               = False
_stats = {
    "frames_upstream": 0,
    "frames_forwarded": 0,
    "frames_dropped": 0,
    "frames_corrupted": 0,
    "faults_injected": 0,
}


# ── Fault application ─────────────────────────────────────────────────────────

_CORRUPT_PAYLOAD = b"~~CORRUPTED_FRAME~~{invalid json!"


async def _apply(raw: str) -> bytes | None:
    """
    Apply active fault to a raw detection JSON string.
    Returns bytes to send, or None to drop the message entirely.
    Raises ValueError to send a corrupt payload instead.
    """
    f = _fault
    if f is None or not f.active:
        return raw.encode()

    if f.fault_type == FaultType.blackout:
        return None

    if f.fault_type == FaultType.frame_drop:
        if random.random() < f.intensity:
            return None
        return raw.encode()

    if f.fault_type == FaultType.latency_spike:
        await asyncio.sleep(f.intensity / 1000.0)
        return raw.encode()

    if f.fault_type == FaultType.corrupt_frame:
        if random.random() < f.intensity:
            raise ValueError("corrupt_frame")
        return raw.encode()

    if f.fault_type == FaultType.p99_inflation:
        msg = json.loads(raw)
        if msg.get("type") not in ("status", "error"):
            inflated = SLO_MS + f.intensity * 100.0
            msg["p99_ms"]  = round(inflated, 2)
            msg["slo_ok"]  = False
            _inflated_p99_g.set(inflated)
        return json.dumps(msg).encode()

    return raw.encode()


# ── Upstream reader (single connection, fan-out to all subscribers) ───────────

async def _upstream_loop() -> None:
    global _upstream_connected
    backoff = 5.0

    while True:
        try:
            print(f"[chaos] connecting upstream → {UPSTREAM_WS_URL}")
            async with websockets.connect(
                UPSTREAM_WS_URL,
                max_size=1024 * 1024,
                open_timeout=60,
                ping_interval=20,
                ping_timeout=40,
            ) as ws:
                _upstream_connected = True
                _upstream_conn_g.set(1)
                print("[chaos] upstream connected")
                backoff = 5.0

                async for raw in ws:
                    _upstream_total.inc()
                    _stats["frames_upstream"] += 1

                    # Parse type for status/error pass-through
                    try:
                        msg_type = json.loads(raw).get("type", "")
                    except Exception:
                        msg_type = ""

                    # Status/error messages pass through unmodified
                    if msg_type in ("status", "error"):
                        payload: bytes | None = raw.encode()
                    else:
                        try:
                            payload = await _apply(raw)
                        except ValueError:
                            payload = _CORRUPT_PAYLOAD
                            _corrupted_total.inc()
                            _stats["frames_corrupted"] += 1

                    if payload is None:
                        _dropped_total.inc()
                        _stats["frames_dropped"] += 1
                        continue

                    _forwarded_total.inc()
                    _stats["frames_forwarded"] += 1

                    # Fan-out to all subscriber queues
                    dead: list[asyncio.Queue] = []
                    for q in list(_subscribers):
                        try:
                            q.put_nowait(payload)
                        except asyncio.QueueFull:
                            dead.append(q)
                    for q in dead:
                        if q in _subscribers:
                            _subscribers.remove(q)

        except Exception as exc:
            _upstream_connected = False
            _upstream_conn_g.set(0)
            print(f"[chaos] upstream error: {exc} — retry in {backoff:.0f}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)


def _set_fault(f: ActiveFault | None) -> None:
    global _fault
    # Clear all fault gauges
    for ft in FaultType:
        _fault_active_g.labels(fault_type=ft.value).set(0)
        _injected_lat_g.set(0)
        _inflated_p99_g.set(0)

    _fault = f
    if f is not None:
        _fault_active_g.labels(fault_type=f.fault_type.value).set(1)
        _stats["faults_injected"] += 1
        if f.fault_type == FaultType.latency_spike:
            _injected_lat_g.set(f.intensity)


# ── Request models ────────────────────────────────────────────────────────────

class InjectRequest(BaseModel):
    fault_type: FaultType
    intensity:  float = Field(default=1.0, ge=0.0, le=100.0, description=(
        "blackout: ignored | "
        "frame_drop: drop fraction [0,1] | "
        "latency_spike: delay in ms | "
        "corrupt_frame: corrupt fraction [0,1] | "
        "p99_inflation: added ms above 40ms SLO (1.0 → 140ms p99)"
    ))
    duration_s: float = Field(default=30.0, gt=0.0, le=300.0)


# ── FastAPI app ───────────────────────────────────────────────────────────────

@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    asyncio.create_task(_upstream_loop())
    _subscribers_g.set(0)
    yield


web = FastAPI(title="perception-sentinel-chaos", version="0.1.0", lifespan=_lifespan)


@web.post("/inject", status_code=201)
async def inject_fault(req: InjectRequest) -> dict:
    """Start fault injection. Replaces any currently active fault."""
    f = ActiveFault(
        fault_type=req.fault_type,
        intensity=req.intensity,
        duration_s=req.duration_s,
    )
    _set_fault(f)
    print(
        f"[chaos] INJECT  type={f.fault_type.value}  "
        f"intensity={f.intensity}  duration={f.duration_s}s"
    )
    return {"injected": True, **f.to_dict()}


@web.delete("/inject", status_code=200)
async def clear_fault() -> dict:
    """Stop active fault injection immediately."""
    was_active = _fault is not None and _fault.active
    _set_fault(None)
    print("[chaos] fault cleared")
    return {"cleared": True, "was_active": was_active}


@web.get("/status")
async def status() -> dict:
    return {
        "upstream_connected": _upstream_connected,
        "subscribers": len(_subscribers),
        "fault": _fault.to_dict() if _fault else None,
        "stats": dict(_stats),
    }


@web.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "upstream_connected": _upstream_connected,
        "upstream_url": UPSTREAM_WS_URL,
        "active_fault": _fault.fault_type.value if (_fault and _fault.active) else None,
        "subscribers": len(_subscribers),
    }


@web.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@web.websocket("/ws/detections")
async def ws_detections(ws: WebSocket) -> None:
    """
    Proxied detection stream with fault injection applied.
    Same schema as perception /ws/detections — drop-in replacement.
    Point PERCEPTION_WS_URL=ws://localhost:9100/ws/detections at watchdog.
    """
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=32)
    _subscribers.append(q)
    _subscribers_g.set(len(_subscribers))
    print(f"[chaos] client connected  subscribers={len(_subscribers)}")

    try:
        while True:
            try:
                payload = q.get_nowait()
                await ws.send_bytes(payload)
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.025)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"[chaos] client error: {exc}")
    finally:
        if q in _subscribers:
            _subscribers.remove(q)
        _subscribers_g.set(len(_subscribers))
        print(f"[chaos] client disconnected  subscribers={len(_subscribers)}")


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(web, host="0.0.0.0", port=PORT, reload=False)
