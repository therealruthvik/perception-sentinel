"""
control/server.py — Vehicle control arbiter for perception-sentinel.

Accepts control commands from two sources:
  POST /control   — from fallback server (Nemotron 550B, validated by guardrails)
  POST /command   — from primary perception controller (YOLOv8-derived, future)

Arbitration: fallback preempts primary for FALLBACK_HOLD_SECS after each
trigger. Emergency stops skip EMA smoothing and apply immediately.

Simulates a vehicle physics model at 20 Hz since CARLA server is replay-only
(no live vehicle). In a live CARLA deployment, replace _apply_to_carla() with
the CARLA Python API client.

Endpoints:
    POST /control       — fallback command (from fallback/server.py)
    POST /command       — primary command (steering, throttle, brake, source)
    GET  /health        — arbiter state + vehicle state
    GET  /metrics       — Prometheus metrics
    WS   /ws/telemetry  — 10 Hz vehicle state stream

Config (env vars):
    FALLBACK_HOLD_SECS  seconds to lock out primary after fallback trigger (default: 5)
    PORT                server port (default: 8002)

Run:
    pip install fastapi uvicorn prometheus-client
    python -m control.server
"""
import asyncio
import contextlib
import json
import math
import os
import time

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketDisconnect

FALLBACK_HOLD_SECS = float(os.getenv("FALLBACK_HOLD_SECS", "5.0"))
PORT = int(os.getenv("CONTROL_PORT", "8002"))

# Simplified vehicle params
_MAX_SPEED_MS = 14.0       # ~50 km/h top speed
_SIM_DT = 0.05             # 20 Hz simulation tick
_SMOOTH_ALPHA = 0.25       # EMA weight for incoming commands (non-emergency)
_STEER_RATE_LIMIT = 0.15   # max |Δsteering| per tick (prevents snap steering)

# ── Prometheus metrics ────────────────────────────────────────────────────────

_cmd_total = Counter(
    "control_commands_total",
    "Control commands received",
    ["source", "action"],
)
_emergency_total = Counter(
    "control_emergency_stop_total",
    "Emergency stop commands applied",
    ["source"],
)
_arbiter_switch = Counter(
    "control_arbiter_switch_total",
    "Times arbiter switched active controller",
    ["from_source", "to_source"],
)
_speed = Gauge("control_vehicle_speed_ms", "Simulated vehicle speed (m/s)")
_throttle_g = Gauge("control_vehicle_throttle", "Current applied throttle [0,1]")
_brake_g = Gauge("control_vehicle_brake", "Current applied brake [0,1]")
_steering_g = Gauge("control_vehicle_steering", "Current applied steering [-1,1]")
_fallback_active_g = Gauge(
    "control_fallback_active",
    "1 when fallback controller is active, 0 when primary",
)

# ── Vehicle state (single asyncio loop, no locks needed) ─────────────────────

_vstate: dict = {
    # Commanded inputs (smoothed)
    "throttle": 0.0,
    "brake": 0.0,
    "steering": 0.0,
    # Simulated outputs
    "speed_ms": 0.0,
    "heading_deg": 0.0,
    "x_m": 0.0,
    "y_m": 0.0,
    # Arbiter
    "active_source": "primary",
    "fallback_locked_until": 0.0,
    # Last command metadata
    "last_cmd_ts": None,
    "last_cmd_source": None,
    "last_action": None,
    "last_reason": None,
    # Telemetry subscribers
    "subscribers": [],
}


# ── Smoothing + limits ────────────────────────────────────────────────────────

def _ema(current: float, target: float, alpha: float) -> float:
    return current + alpha * (target - current)


def _apply_command(throttle: float, brake: float, steering: float, emergency: bool) -> None:
    """Update _vstate commanded inputs. Emergency stops skip EMA."""
    if emergency:
        _vstate["throttle"] = 0.0
        _vstate["brake"] = 1.0
        _vstate["steering"] = 0.0
        return

    # Rate-limit steering to prevent snap
    steer_delta = steering - _vstate["steering"]
    if abs(steer_delta) > _STEER_RATE_LIMIT:
        steering = _vstate["steering"] + math.copysign(_STEER_RATE_LIMIT, steer_delta)

    _vstate["throttle"] = _ema(_vstate["throttle"], throttle, _SMOOTH_ALPHA)
    _vstate["brake"] = _ema(_vstate["brake"], brake, _SMOOTH_ALPHA)
    _vstate["steering"] = _ema(_vstate["steering"], steering, _SMOOTH_ALPHA)

    # Hard clamp after smoothing
    _vstate["throttle"] = max(0.0, min(1.0, _vstate["throttle"]))
    _vstate["brake"] = max(0.0, min(1.0, _vstate["brake"]))
    _vstate["steering"] = max(-1.0, min(1.0, _vstate["steering"]))


# ── Physics simulation ────────────────────────────────────────────────────────

async def _sim_loop() -> None:
    """20 Hz vehicle simulation. Runs indefinitely as asyncio background task."""
    while True:
        await asyncio.sleep(_SIM_DT)

        t = _vstate["throttle"]
        b = _vstate["brake"]
        s = _vstate["steering"]
        v = _vstate["speed_ms"]

        # Simplified longitudinal model: accel from throttle, decel from brake + drag
        accel = t * _MAX_SPEED_MS * 0.6   # throttle drives acceleration
        decel = b * _MAX_SPEED_MS * 1.5 + v * 0.05  # brake + aero drag
        v = max(0.0, v + (accel - decel) * _SIM_DT)
        _vstate["speed_ms"] = min(v, _MAX_SPEED_MS)

        # Simplified lateral model: heading change proportional to steering * speed
        yaw_rate = s * v * 0.8  # rad/s (simplified bicycle model)
        _vstate["heading_deg"] = (_vstate["heading_deg"] + math.degrees(yaw_rate * _SIM_DT)) % 360.0

        # Dead-reckoning position
        heading_rad = math.radians(_vstate["heading_deg"])
        _vstate["x_m"] += v * math.cos(heading_rad) * _SIM_DT
        _vstate["y_m"] += v * math.sin(heading_rad) * _SIM_DT

        # Update Prometheus gauges
        _speed.set(_vstate["speed_ms"])
        _throttle_g.set(_vstate["throttle"])
        _brake_g.set(_vstate["brake"])
        _steering_g.set(_vstate["steering"])

        # Broadcast telemetry to WS subscribers
        if _vstate["subscribers"]:
            snapshot = _telemetry_snapshot()
            dead: list[asyncio.Queue] = []
            for q in _vstate["subscribers"]:
                try:
                    q.put_nowait(snapshot)
                except asyncio.QueueFull:
                    dead.append(q)
            for q in dead:
                _vstate["subscribers"].remove(q)


def _telemetry_snapshot() -> dict:
    return {
        "ts": time.time(),
        "active_source": _vstate["active_source"],
        "speed_ms": round(_vstate["speed_ms"], 3),
        "speed_kmh": round(_vstate["speed_ms"] * 3.6, 1),
        "heading_deg": round(_vstate["heading_deg"], 2),
        "x_m": round(_vstate["x_m"], 2),
        "y_m": round(_vstate["y_m"], 2),
        "throttle": round(_vstate["throttle"], 4),
        "brake": round(_vstate["brake"], 4),
        "steering": round(_vstate["steering"], 4),
        "last_action": _vstate["last_action"],
        "last_cmd_source": _vstate["last_cmd_source"],
        "fallback_locked": time.time() < _vstate["fallback_locked_until"],
    }


# ── Arbiter ───────────────────────────────────────────────────────────────────

def _arbiter_accept(source: str) -> bool:
    """True if source is allowed to issue commands right now."""
    if source == "fallback":
        return True
    # Primary blocked while fallback hold is active
    return time.time() >= _vstate["fallback_locked_until"]


def _record_command(
    source: str,
    action: str,
    throttle: float,
    brake: float,
    steering: float,
    reason: str | None,
    emergency: bool,
) -> None:
    prev = _vstate["active_source"]
    if source != prev:
        _arbiter_switch.labels(from_source=prev, to_source=source).inc()
        _fallback_active_g.set(1 if source == "fallback" else 0)

    _vstate["active_source"] = source
    _vstate["last_cmd_ts"] = time.time()
    _vstate["last_cmd_source"] = source
    _vstate["last_action"] = action
    _vstate["last_reason"] = reason

    _cmd_total.labels(source=source, action=action).inc()
    if emergency:
        _emergency_total.labels(source=source).inc()

    _apply_command(throttle, brake, steering, emergency)

    print(
        f"[control] {source:8s}  {action:20s}  "
        f"thr={throttle:.2f}  brk={brake:.2f}  str={steering:+.2f}  "
        f"{'EMERGENCY ' if emergency else ''}"
        f"v={_vstate['speed_ms']:.1f}m/s"
    )


# ── Request models ────────────────────────────────────────────────────────────

class FallbackCommand(BaseModel):
    """Payload from fallback/server.py POST /control."""
    action: str
    steering: float = Field(ge=-1.0, le=1.0)
    throttle: float = Field(ge=0.0, le=1.0)
    brake: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    guardrails_blocked: bool = False


class PrimaryCommand(BaseModel):
    """Payload from primary perception-based controller (future)."""
    steering: float = Field(ge=-1.0, le=1.0)
    throttle: float = Field(ge=0.0, le=1.0)
    brake: float = Field(ge=0.0, le=1.0)
    source: str = "primary"
    action: str = "primary_control"


# ── FastAPI app ───────────────────────────────────────────────────────────────

@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    asyncio.create_task(_sim_loop())
    _fallback_active_g.set(0)
    yield


web = FastAPI(title="perception-sentinel-control", version="0.1.0", lifespan=_lifespan)


@web.post("/control")
async def receive_fallback_command(cmd: FallbackCommand) -> dict:
    """
    Endpoint for fallback/server.py.
    Fallback always preempts primary; holds lock for FALLBACK_HOLD_SECS.
    """
    emergency = cmd.action == "emergency_stop"
    _vstate["fallback_locked_until"] = time.time() + FALLBACK_HOLD_SECS

    _record_command(
        source="fallback",
        action=cmd.action,
        throttle=cmd.throttle,
        brake=cmd.brake,
        steering=cmd.steering,
        reason=cmd.reason,
        emergency=emergency,
    )

    return {
        "accepted": True,
        "source": "fallback",
        "action": cmd.action,
        "applied": {
            "throttle": round(_vstate["throttle"], 4),
            "brake": round(_vstate["brake"], 4),
            "steering": round(_vstate["steering"], 4),
        },
        "vehicle": {
            "speed_ms": round(_vstate["speed_ms"], 2),
            "speed_kmh": round(_vstate["speed_ms"] * 3.6, 1),
        },
        "fallback_hold_until": _vstate["fallback_locked_until"],
    }


@web.post("/command")
async def receive_primary_command(cmd: PrimaryCommand) -> dict:
    """
    Endpoint for primary perception controller (built in future step).
    Rejected while fallback hold is active.
    """
    if not _arbiter_accept(cmd.source):
        remaining = _vstate["fallback_locked_until"] - time.time()
        return {
            "accepted": False,
            "reason": f"fallback_hold_active: {remaining:.1f}s remaining",
        }

    _record_command(
        source="primary",
        action=cmd.action,
        throttle=cmd.throttle,
        brake=cmd.brake,
        steering=cmd.steering,
        reason=None,
        emergency=False,
    )

    return {
        "accepted": True,
        "source": "primary",
        "action": cmd.action,
        "applied": {
            "throttle": round(_vstate["throttle"], 4),
            "brake": round(_vstate["brake"], 4),
            "steering": round(_vstate["steering"], 4),
        },
        "vehicle": {
            "speed_ms": round(_vstate["speed_ms"], 2),
            "speed_kmh": round(_vstate["speed_ms"] * 3.6, 1),
        },
    }


@web.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "active_source": _vstate["active_source"],
        "fallback_locked": time.time() < _vstate["fallback_locked_until"],
        "fallback_hold_secs": FALLBACK_HOLD_SECS,
        "vehicle": _telemetry_snapshot(),
        "last_cmd_ts": _vstate["last_cmd_ts"],
        "last_action": _vstate["last_action"],
        "last_reason": _vstate["last_reason"],
    }


@web.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@web.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    """
    Streams vehicle telemetry at ~10 Hz.

    Message schema:
      {"ts": float, "active_source": str, "speed_ms": float, "speed_kmh": float,
       "heading_deg": float, "x_m": float, "y_m": float,
       "throttle": float, "brake": float, "steering": float,
       "last_action": str, "last_cmd_source": str, "fallback_locked": bool}
    """
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=20)
    _vstate["subscribers"].append(q)

    try:
        tick = 0
        while True:
            try:
                snapshot = q.get_nowait()
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.1)
                continue

            # Downsample sim (20 Hz) to telemetry (10 Hz)
            tick += 1
            if tick % 2 == 0:
                await ws.send_text(json.dumps(snapshot))
    except WebSocketDisconnect:
        pass
    finally:
        if q in _vstate["subscribers"]:
            _vstate["subscribers"].remove(q)


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(web, host="0.0.0.0", port=PORT, reload=False)
