"""
watchdog/monitor.py — SLO monitor for perception-sentinel.

Subscribes to perception /ws/detections, tracks consecutive SLO breaches,
fires a POST to the fallback trigger when threshold is crossed.

Config (env vars):
    PERCEPTION_WS_URL   wss://<modal-url>/ws/detections
    FALLBACK_URL        http://localhost:8001/trigger  (fallback service, built next)
    BREACH_THRESHOLD    consecutive breaches before trigger (default: 3)
    PORT                metrics/health port (default: 9101)

Run:
    pip install fastapi uvicorn websockets httpx prometheus-client
    python -m watchdog.monitor
"""
import asyncio
import contextlib
import json
import os
import time

import httpx
import uvicorn
import websockets
from fastapi import FastAPI
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

PERCEPTION_WS_URL = os.getenv(
    "PERCEPTION_WS_URL",
    "wss://therealruthvik--perception-sentinel-perception-serve.modal.run/ws/detections",
)
FALLBACK_URL = os.getenv("FALLBACK_URL", "http://localhost:8001/trigger")
BREACH_THRESHOLD = int(os.getenv("BREACH_THRESHOLD", "3"))
PORT = int(os.getenv("WATCHDOG_PORT", "9101"))

# ── Prometheus metrics ────────────────────────────────────────────────────────

_frames = Counter("watchdog_frames_total", "Frames received from perception pipeline")
_breaches = Counter("watchdog_slo_breach_total", "Frames where perception reported SLO breach")
_triggers = Counter("watchdog_fallback_trigger_total", "Fallback activations fired by watchdog")
_p99 = Gauge("watchdog_p99_latency_ms", "Latest p99 latency reported by perception (ms)")
_consecutive = Gauge("watchdog_consecutive_breach_count", "Current consecutive-breach streak")
_ws_up = Gauge("watchdog_ws_connected", "1 = connected to perception WS, 0 = disconnected")

# ── Shared state (single asyncio event loop, no locks needed) ─────────────────

_state: dict = {
    "connected": False,
    "consecutive_breaches": 0,
    "p99_ms": None,
    "total_frames": 0,
    "total_breaches": 0,
    "total_triggers": 0,
    "last_frame_ts": None,
    "last_breach_ts": None,
    "last_trigger_ts": None,
}


# ── Fallback fire ─────────────────────────────────────────────────────────────

async def _fire_fallback(p99_ms: float, streak: int) -> None:
    payload = {
        "reason": "slo_breach",
        "p99_ms": p99_ms,
        "consecutive_breaches": streak,
        "ts": time.time(),
    }
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(FALLBACK_URL, json=payload)
            print(f"[watchdog] fallback trigger → HTTP {resp.status_code}")
    except Exception as exc:
        # Fallback service not yet deployed; log and continue
        print(f"[watchdog] fallback unreachable: {exc}")

    _triggers.inc()
    _state["total_triggers"] += 1
    _state["last_trigger_ts"] = time.time()


# ── WebSocket monitor loop ────────────────────────────────────────────────────

async def _monitor_loop() -> None:
    backoff = 5.0
    while True:
        try:
            print(f"[watchdog] connecting → {PERCEPTION_WS_URL}")
            async with websockets.connect(
                PERCEPTION_WS_URL,
                max_size=1024 * 1024,
                open_timeout=60,
                ping_interval=20,
                ping_timeout=40,
            ) as ws:
                _state["connected"] = True
                _ws_up.set(1)
                print("[watchdog] connected to perception pipeline")
                backoff = 5.0

                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
                    except asyncio.TimeoutError:
                        # No frame in 10s at 20Hz = load-balancer-alive but app-dead
                        print("[watchdog] no frame in 10s — forcing reconnect")
                        break
                    msg = json.loads(raw)

                    if msg.get("type") in ("status", "error"):
                        print(f"[watchdog] perception: {msg.get('msg', '')}")
                        if msg.get("type") == "error":
                            break
                        continue

                    p99 = float(msg.get("p99_ms", 0.0))
                    slo_ok: bool = msg.get("slo_ok", True)
                    now = time.time()

                    _state["p99_ms"] = p99
                    _state["last_frame_ts"] = now
                    _state["total_frames"] += 1
                    _frames.inc()
                    _p99.set(p99)

                    if not slo_ok:
                        streak = _state["consecutive_breaches"] + 1
                        _state["consecutive_breaches"] = streak
                        _state["last_breach_ts"] = now
                        _state["total_breaches"] += 1
                        _breaches.inc()
                        _consecutive.set(streak)

                        print(
                            f"[watchdog] BREACH  p99={p99:.1f}ms  streak={streak}/{BREACH_THRESHOLD}"
                        )

                        if streak >= BREACH_THRESHOLD:
                            print(
                                f"[watchdog] breach threshold hit — firing fallback"
                            )
                            await _fire_fallback(p99, streak)
                            _state["consecutive_breaches"] = 0
                            _consecutive.set(0)
                    else:
                        if _state["consecutive_breaches"] > 0:
                            print(
                                f"[watchdog] SLO recovered after "
                                f"{_state['consecutive_breaches']} consecutive breaches"
                            )
                        _state["consecutive_breaches"] = 0
                        _consecutive.set(0)

        except Exception as exc:
            _state["connected"] = False
            _ws_up.set(0)
            print(f"[watchdog] WS error: {exc} — retry in {backoff:.0f}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)


# ── FastAPI app ───────────────────────────────────────────────────────────────

@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    asyncio.create_task(_monitor_loop())
    yield


web = FastAPI(title="perception-sentinel-watchdog", version="0.1.0", lifespan=_lifespan)


@web.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "ws_connected": _state["connected"],
        "p99_ms": _state["p99_ms"],
        "consecutive_breaches": _state["consecutive_breaches"],
        "breach_threshold": BREACH_THRESHOLD,
        "total_frames": _state["total_frames"],
        "total_breaches": _state["total_breaches"],
        "total_triggers": _state["total_triggers"],
        "last_frame_ts": _state["last_frame_ts"],
        "last_breach_ts": _state["last_breach_ts"],
        "last_trigger_ts": _state["last_trigger_ts"],
    }


@web.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(web, host="0.0.0.0", port=PORT, reload=False)
