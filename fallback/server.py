"""
fallback/server.py — Nemotron 550B fallback controller for perception-sentinel.

Receives SLO breach triggers from watchdog, calls Nemotron via NVIDIA NIM,
validates output through NeMo Guardrails, forwards control action to
the control server (built in next step).

Endpoints:
    POST /trigger       — watchdog breach notification
    GET  /health        — service status
    GET  /metrics       — Prometheus metrics

Config (env vars):
    NVIDIA_API_KEY          required for Nemotron calls
    CONTROL_URL             http://localhost:8002/control (next module)
    PORT                    default: 8001

Run:
    pip install fastapi uvicorn httpx prometheus-client nemoguardrails
    python -m fallback.server
"""
import asyncio
import os
import time

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from fallback import guardrails, nemotron

CONTROL_URL = os.getenv("CONTROL_URL", "http://localhost:8002/control")
PORT = int(os.getenv("FALLBACK_PORT", "8001"))

# ── Prometheus metrics ────────────────────────────────────────────────────────

_triggers_received = Counter(
    "fallback_trigger_received_total",
    "Breach trigger POSTs received from watchdog",
)
_nemotron_calls = Counter("fallback_nemotron_calls_total", "Nemotron API calls made")
_nemotron_errors = Counter("fallback_nemotron_errors_total", "Nemotron API call failures")
_guardrails_blocks = Counter(
    "fallback_guardrails_block_total",
    "Control outputs blocked by validation (deterministic + NeMo)",
)
_control_forwards = Counter(
    "fallback_control_forward_total",
    "Validated control actions forwarded to control server",
)
_control_errors = Counter(
    "fallback_control_forward_error_total",
    "Failures forwarding validated actions to control server",
)
_latency_hist = Histogram(
    "fallback_pipeline_latency_seconds",
    "End-to-end latency: trigger received → control action forwarded",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)
_active_fallback = Gauge(
    "fallback_active",
    "1 when fallback is actively handling a breach, 0 otherwise",
)

# ── State ─────────────────────────────────────────────────────────────────────

_state: dict = {
    "total_triggers": 0,
    "total_blocks": 0,
    "total_forwards": 0,
    "last_trigger_ts": None,
    "last_action": None,
    "last_block_reason": None,
    "nemotron_available": None,
}


# ── Request / response models ─────────────────────────────────────────────────

class TriggerRequest(BaseModel):
    reason: str
    p99_ms: float
    consecutive_breaches: int
    ts: float
    context: dict | None = None


class TriggerResponse(BaseModel):
    received: bool
    action: dict
    passed_guardrails: bool
    guardrail_reason: str
    forwarded_to_control: bool
    pipeline_latency_ms: float


# ── Control forward ───────────────────────────────────────────────────────────

async def _forward_to_control(action: dict) -> bool:
    """POST validated action to control server. Returns True on success."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.post(CONTROL_URL, json=action)
            resp.raise_for_status()
            return True
    except Exception as exc:
        # Control server not yet deployed — log and continue
        print(f"[fallback] control forward failed (control module not yet built): {exc}")
        return False


# ── FastAPI app ───────────────────────────────────────────────────────────────

web = FastAPI(title="perception-sentinel-fallback", version="0.1.0")


@web.post("/trigger", response_model=TriggerResponse)
async def trigger(req: TriggerRequest) -> TriggerResponse:
    t_start = time.perf_counter()
    _triggers_received.inc()
    _state["total_triggers"] += 1
    _state["last_trigger_ts"] = time.time()
    _active_fallback.set(1)

    print(
        f"[fallback] trigger  reason={req.reason!r}  "
        f"p99={req.p99_ms:.1f}ms  streak={req.consecutive_breaches}"
    )

    # ── Call Nemotron ──────────────────────────────────────────────────────────
    raw_action: dict | None = None
    try:
        _nemotron_calls.inc()
        raw_action = await nemotron.call_nemotron(
            p99_ms=req.p99_ms,
            consecutive_breaches=req.consecutive_breaches,
            context=req.context,
        )
        _state["nemotron_available"] = True
        print(f"[fallback] Nemotron → {raw_action.get('action')} (conf={raw_action.get('confidence')})")
    except Exception as exc:
        _nemotron_errors.inc()
        _state["nemotron_available"] = False
        print(f"[fallback] Nemotron call failed: {exc} — using safe default")
        raw_action = guardrails.SAFE_DEFAULT.copy()
        raw_action["reason"] = f"nemotron_error: {exc}"

    # ── Validate through guardrails ───────────────────────────────────────────
    final_action, passed, gr_reason = await guardrails.validate(raw_action, req.p99_ms)

    if not passed:
        _guardrails_blocks.inc()
        _state["total_blocks"] += 1
        _state["last_block_reason"] = gr_reason
        print(f"[fallback] guardrails BLOCKED: {gr_reason} → emergency_stop")

    _state["last_action"] = final_action

    # ── Forward to control server ─────────────────────────────────────────────
    forwarded = await _forward_to_control(final_action)
    if forwarded:
        _control_forwards.inc()
        _state["total_forwards"] += 1
    else:
        _control_errors.inc()

    elapsed_ms = (time.perf_counter() - t_start) * 1000
    _latency_hist.observe(elapsed_ms / 1000)
    _active_fallback.set(0)

    print(
        f"[fallback] done  action={final_action['action']}  "
        f"guardrails={'ok' if passed else 'BLOCKED'}  "
        f"forwarded={forwarded}  latency={elapsed_ms:.0f}ms"
    )

    return TriggerResponse(
        received=True,
        action=final_action,
        passed_guardrails=passed,
        guardrail_reason=gr_reason,
        forwarded_to_control=forwarded,
        pipeline_latency_ms=round(elapsed_ms, 1),
    )


@web.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "nemotron_model": nemotron.NEMOTRON_MODEL,
        "nemotron_available": _state["nemotron_available"],
        "nvidia_api_key_set": bool(nemotron.NVIDIA_API_KEY),
        "control_url": CONTROL_URL,
        "total_triggers": _state["total_triggers"],
        "total_blocks": _state["total_blocks"],
        "total_forwards": _state["total_forwards"],
        "last_trigger_ts": _state["last_trigger_ts"],
        "last_action": _state["last_action"],
        "last_block_reason": _state["last_block_reason"],
    }


@web.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(web, host="0.0.0.0", port=PORT, reload=False)
