#!/usr/bin/env python3
"""
tests/integration.py — perception-sentinel full-stack test suite.

Covers every checklist step: pre-flight, carla_server, perception,
watchdog, fallback (LLM + guardrails unit), control, end-to-end.

Run modes:
    # Local services only (no Modal, no LLM):
    pytest tests/integration.py -v -m "not modal and not llm"

    # Full suite:
    CARLA_URL=https://... PERCEPTION_URL=https://... NVIDIA_API_KEY=... \\
    pytest tests/integration.py -v

    # Speed up hold-related tests:
    FALLBACK_HOLD_SECS=1 pytest tests/integration.py -v

    # Run directly:
    python tests/integration.py -v

Config env vars:
    CARLA_URL          https://<modal-url>          skip CARLA tests if unset
    PERCEPTION_URL     https://<modal-url>          skip perception tests if unset
    NVIDIA_API_KEY                                  skip LLM tests if unset
    WATCHDOG_URL       http://localhost:9101         (default)
    FALLBACK_SVC_URL   http://localhost:8001         (default)
    CONTROL_SVC_URL    http://localhost:8002         (default)

Deps:
    pip install pytest pytest-asyncio httpx websockets
    # pytest-asyncio required for WS tests; guardrails unit tests run without it
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest

# Project root on sys.path so local module imports work (guardrails unit tests)
sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Config ────────────────────────────────────────────────────────────────────

CARLA_URL        = os.getenv("CARLA_URL", "")
PERCEPTION_URL   = os.getenv("PERCEPTION_URL", "")
NVIDIA_API_KEY   = os.getenv("NVIDIA_API_KEY", "")
WATCHDOG_URL     = os.getenv("WATCHDOG_URL",    "http://localhost:9101")
FALLBACK_SVC_URL = os.getenv("FALLBACK_SVC_URL", "http://localhost:8001")
CONTROL_SVC_URL  = os.getenv("CONTROL_SVC_URL",  "http://localhost:8002")
CHAOS_URL        = os.getenv("CHAOS_URL",         "http://localhost:9100")

HTTP_TIMEOUT = 10.0
LLM_TIMEOUT  = 20.0   # Nemotron cold starts can be slow
WS_TIMEOUT   = 60.0   # Modal container cold starts

# ── Pytest marks ──────────────────────────────────────────────────────────────

def pytest_configure(config):
    config.addinivalue_line("markers", "modal: test requires Modal-deployed service")
    config.addinivalue_line("markers", "llm:   test calls Nemotron (NVIDIA_API_KEY required)")
    config.addinivalue_line("markers", "local: test requires only local services")

needs_carla      = pytest.mark.skipif(not CARLA_URL,      reason="CARLA_URL not set — deploy carla_server first")
needs_perception = pytest.mark.skipif(not PERCEPTION_URL, reason="PERCEPTION_URL not set — deploy perception first")
needs_llm        = pytest.mark.skipif(not NVIDIA_API_KEY, reason="NVIDIA_API_KEY not set")


# ── Session warmup ────────────────────────────────────────────────────────────

@pytest.fixture(scope="session", autouse=True)
def wait_for_pipeline_warm():
    """Block until perception + watchdog have >100 frames in window.

    Prevents WS tests from running during CARLA→perception reconnect gaps
    when the rolling window is empty and detections aren't flowing yet.
    """
    import httpx

    if not PERCEPTION_URL:
        yield
        return

    deadline = time.time() + 180
    while time.time() < deadline:
        try:
            ph = httpx.get(f"{PERCEPTION_URL}/health", timeout=5.0).json()
            wh = httpx.get(f"{WATCHDOG_URL}/health", timeout=5.0).json()
            carla_ok = True
            if CARLA_URL:
                ch = httpx.get(f"{CARLA_URL}/health", timeout=5.0).json()
                carla_ok = ch.get("status") == "ok"
            if (
                ph.get("frames_in_window", 0) >= 100
                and (wh.get("total_frames") or 0) >= 20
                and carla_ok
            ):
                break
        except Exception:
            pass
        time.sleep(3)

    yield


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ws(https_url: str, path: str) -> str:
    return https_url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://") + path


def _get(base: str, path: str, timeout: float = HTTP_TIMEOUT):
    import httpx
    return httpx.get(f"{base}{path}", timeout=timeout)


def _post(base: str, path: str, body: dict, timeout: float = HTTP_TIMEOUT):
    import httpx
    return httpx.post(f"{base}{path}", json=body, timeout=timeout)


async def _ws_collect(url: str, n: int, skip_types: tuple = ("status",), timeout: float = WS_TIMEOUT) -> list[dict]:
    """Connect to WS URL, collect n non-control messages, return them."""
    import websockets
    frames: list[dict] = []
    async with websockets.connect(url, max_size=50 * 1024 * 1024, open_timeout=timeout) as ws:
        async def _read():
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") in skip_types:
                    continue
                frames.append(msg)
                if len(frames) >= n:
                    break
        await asyncio.wait_for(_read(), timeout=timeout)
    return frames


# ═════════════════════════════════════════════════════════════════════════════
# 0. Pre-flight
# ═════════════════════════════════════════════════════════════════════════════

class TestPreFlight:

    def test_dep_httpx(self):
        import httpx  # noqa

    def test_dep_websockets(self):
        import websockets  # noqa

    def test_dep_prometheus_client(self):
        import prometheus_client  # noqa

    def test_dep_fastapi(self):
        import fastapi  # noqa

    def test_dep_uvicorn(self):
        import uvicorn  # noqa

    def test_dep_pydantic(self):
        import pydantic  # noqa

    def test_nvidia_api_key_set(self):
        """Warn (not fail) if key is missing — LLM tests auto-skip."""
        if not NVIDIA_API_KEY:
            pytest.skip("NVIDIA_API_KEY not set — all @needs_llm tests will skip")

    @pytest.mark.skipif(not (CARLA_URL or PERCEPTION_URL), reason="no Modal URLs — skip modal CLI check")
    def test_modal_cli_available(self):
        import subprocess
        r = subprocess.run(["modal", "--version"], capture_output=True, text=True)
        assert r.returncode == 0, f"modal CLI missing: {r.stderr}"


# ═════════════════════════════════════════════════════════════════════════════
# 1. carla_server  (Modal)
# ═════════════════════════════════════════════════════════════════════════════

@needs_carla
@pytest.mark.modal
class TestCarlaServer:

    def test_health_status_ok(self):
        r = _get(CARLA_URL, "/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_health_source_is_replay(self):
        assert _get(CARLA_URL, "/health").json()["source"] == "dataset-replay"

    def test_health_lists_both_sensors(self):
        sensors = _get(CARLA_URL, "/health").json()["sensors"]
        assert any("camera" in s for s in sensors), f"camera missing from sensors: {sensors}"
        assert any("lidar"  in s for s in sensors), f"lidar missing from sensors: {sensors}"

    @pytest.mark.asyncio
    async def test_ws_receives_camera_frame(self):
        frames = await _ws_collect(_ws(CARLA_URL, "/ws"), n=1, skip_types=("status", "error", "lidar"))
        msg = frames[0]
        assert msg["type"] == "camera"
        assert msg["width"] == 640 and msg["height"] == 480
        assert len(msg["frame"]) > 1000, "camera frame base64 suspiciously small"

    @pytest.mark.asyncio
    async def test_ws_receives_lidar_frame(self):
        frames = await _ws_collect(_ws(CARLA_URL, "/ws"), n=1, skip_types=("status", "error", "camera"))
        msg = frames[0]
        assert msg["type"] == "lidar"
        assert msg["shape"][1] == 4,    "LiDAR shape should be [N, 4]"
        assert msg["shape"][0] > 500,   "too few LiDAR points"

    @pytest.mark.asyncio
    async def test_ws_frame_timestamp_increases(self):
        """Two consecutive frames should have non-decreasing ts."""
        received: list[dict] = []
        import websockets
        async with websockets.connect(_ws(CARLA_URL, "/ws"), max_size=50 * 1024 * 1024, open_timeout=WS_TIMEOUT) as ws:
            async def _read():
                async for raw in ws:
                    msg = json.loads(raw)
                    if msg.get("type") == "camera":
                        received.append(msg)
                    if len(received) >= 2:
                        break
            await asyncio.wait_for(_read(), timeout=WS_TIMEOUT)
        assert received[1]["ts"] >= received[0]["ts"]


# ═════════════════════════════════════════════════════════════════════════════
# 2. perception  (Modal)
# ═════════════════════════════════════════════════════════════════════════════

@needs_perception
@pytest.mark.modal
class TestPerception:

    def test_health_status_ok(self):
        r = _get(PERCEPTION_URL, "/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_health_model_name(self):
        assert _get(PERCEPTION_URL, "/health").json()["model"] == "yolov8n"

    def test_health_slo_threshold_40ms(self):
        assert _get(PERCEPTION_URL, "/health").json()["slo_p99_ms"] == 40.0

    def test_health_p99_is_float_or_none(self):
        p99 = _get(PERCEPTION_URL, "/health").json()["p99_ms"]
        assert p99 is None or isinstance(p99, float)

    def test_metrics_returns_prometheus_format(self):
        r = _get(PERCEPTION_URL, "/metrics")
        assert r.status_code == 200
        assert "# HELP" in r.text

    def test_metrics_contains_required_names(self):
        text = _get(PERCEPTION_URL, "/metrics").text
        for name in (
            "perception_p99_latency_ms",
            "perception_frames_total",
            "perception_slo_breach_total",
            "perception_inference_latency_seconds",
        ):
            assert name in text, f"missing metric: {name}"

    @pytest.mark.asyncio
    async def test_ws_detection_schema(self):
        frames = await _ws_collect(_ws(PERCEPTION_URL, "/ws/detections"), n=1)
        msg = frames[0]
        for field in ("frame", "ts", "latency_ms", "p99_ms", "slo_ok", "detections"):
            assert field in msg, f"missing field: {field}"
        assert isinstance(msg["detections"], list)

    @pytest.mark.asyncio
    async def test_ws_detection_latency_under_100ms(self):
        frames = await _ws_collect(_ws(PERCEPTION_URL, "/ws/detections"), n=1)
        lat = frames[0]["latency_ms"]
        assert lat < 100.0, f"latency {lat:.1f}ms exceeds 100ms sanity check"

    @pytest.mark.asyncio
    async def test_ws_slo_ok_over_20_frames(self):
        """Accumulate 20 frames; final rolling p99 should be <= 40ms."""
        frames = await _ws_collect(_ws(PERCEPTION_URL, "/ws/detections"), n=20)
        final = frames[-1]
        assert final["slo_ok"], (
            f"SLO breached after 20 frames: p99={final['p99_ms']}ms (SLO=40ms)"
        )

    @pytest.mark.asyncio
    async def test_ws_frame_numbers_monotone(self):
        frames = await _ws_collect(_ws(PERCEPTION_URL, "/ws/detections"), n=5)
        nums = [f["frame"] for f in frames]
        assert nums == sorted(nums), f"frame numbers not monotone: {nums}"


# ═════════════════════════════════════════════════════════════════════════════
# 3. watchdog  (local :9101)
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.local
class TestWatchdog:

    def test_health_status_ok(self):
        r = _get(WATCHDOG_URL, "/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_health_required_fields(self):
        body = _get(WATCHDOG_URL, "/health").json()
        for f in ("ws_connected", "p99_ms", "consecutive_breaches",
                  "breach_threshold", "total_frames", "total_breaches", "total_triggers"):
            assert f in body, f"missing health field: {f}"

    def test_health_breach_threshold_is_3(self):
        assert _get(WATCHDOG_URL, "/health").json()["breach_threshold"] == 3

    def test_health_consecutive_breaches_non_negative(self):
        assert _get(WATCHDOG_URL, "/health").json()["consecutive_breaches"] >= 0

    def test_metrics_prometheus_format(self):
        r = _get(WATCHDOG_URL, "/metrics")
        assert r.status_code == 200
        assert "# HELP" in r.text

    def test_metrics_required_names(self):
        text = _get(WATCHDOG_URL, "/metrics").text
        for name in (
            "watchdog_frames_total",
            "watchdog_slo_breach_total",
            "watchdog_fallback_trigger_total",
            "watchdog_p99_latency_ms",
            "watchdog_ws_connected",
            "watchdog_consecutive_breach_count",
        ):
            assert name in text, f"missing metric: {name}"

    @needs_perception
    def test_ws_connected_to_perception(self):
        assert _get(WATCHDOG_URL, "/health").json()["ws_connected"] is True

    @needs_perception
    def test_frames_incrementing_over_1s(self):
        f1 = _get(WATCHDOG_URL, "/health").json()["total_frames"]
        time.sleep(3.0)
        f2 = _get(WATCHDOG_URL, "/health").json()["total_frames"]
        assert f2 > f1, f"total_frames stalled: {f1} → {f2}"

    @needs_perception
    def test_p99_is_positive_float(self):
        p99 = _get(WATCHDOG_URL, "/health").json()["p99_ms"]
        assert isinstance(p99, float) and p99 > 0


# ═════════════════════════════════════════════════════════════════════════════
# 4a. fallback server  (local :8001)
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.local
class TestFallbackServer:

    def _trigger(self, p99: float, streak: int, timeout: float = LLM_TIMEOUT) -> dict:
        r = _post(FALLBACK_SVC_URL, "/trigger", {
            "reason": "integration_test",
            "p99_ms": p99,
            "consecutive_breaches": streak,
            "ts": time.time(),
        }, timeout=timeout)
        assert r.status_code == 200, f"trigger returned {r.status_code}: {r.text}"
        return r.json()

    def test_health_status_ok(self):
        assert _get(FALLBACK_SVC_URL, "/health").json()["status"] == "ok"

    def test_health_nvidia_key_set(self):
        assert _get(FALLBACK_SVC_URL, "/health").json()["nvidia_api_key_set"] is True

    def test_health_required_fields(self):
        body = _get(FALLBACK_SVC_URL, "/health").json()
        for f in ("status", "nemotron_model", "nvidia_api_key_set",
                  "control_url", "total_triggers", "total_blocks", "total_forwards"):
            assert f in body, f"missing health field: {f}"

    def test_metrics_prometheus_format(self):
        r = _get(FALLBACK_SVC_URL, "/metrics")
        assert r.status_code == 200
        assert "# HELP" in r.text

    def test_metrics_required_names(self):
        text = _get(FALLBACK_SVC_URL, "/metrics").text
        for name in (
            "fallback_trigger_received_total",
            "fallback_nemotron_calls_total",
            "fallback_nemotron_errors_total",
            "fallback_guardrails_block_total",
            "fallback_control_forward_total",
            "fallback_pipeline_latency_seconds",
        ):
            assert name in text, f"missing metric: {name}"

    @needs_llm
    @pytest.mark.llm
    def test_trigger_response_schema(self):
        body = self._trigger(50.0, 3)
        for f in ("received", "action", "passed_guardrails", "guardrail_reason",
                  "forwarded_to_control", "pipeline_latency_ms"):
            assert f in body, f"missing response field: {f}"
        assert body["received"] is True

    @needs_llm
    @pytest.mark.llm
    def test_trigger_action_schema(self):
        action = self._trigger(60.0, 3)["action"]
        assert action["action"] in ("conservative_follow", "emergency_stop", "pull_over")
        assert -1.0 <= action["steering"] <= 1.0
        assert 0.0  <= action["throttle"] <= 0.5     # guardrails ceiling
        assert 0.0  <= action["brake"]    <= 1.0
        assert 0.0  <= action["confidence"] <= 1.0

    @needs_llm
    @pytest.mark.llm
    def test_trigger_conservative_breach(self):
        """p99=65ms, streak=3 → conservative action, guardrails pass."""
        body = self._trigger(65.0, 3)
        assert body["action"]["action"] in ("conservative_follow", "pull_over"), (
            f"expected conservative action at p99=65ms, got {body['action']['action']}"
        )
        assert body["passed_guardrails"] is True

    @needs_llm
    @pytest.mark.llm
    def test_trigger_severe_breach_emergency_stop(self):
        """p99=160ms → deterministic guardrails must override to emergency_stop."""
        body = self._trigger(160.0, 15)
        action = body["action"]
        assert action["action"] == "emergency_stop", (
            f"p99=160ms must produce emergency_stop, got {action['action']}"
        )
        assert action["throttle"] == 0.0, "emergency_stop must have throttle=0"
        assert action["brake"]    == 1.0, "emergency_stop must have brake=1"

    @needs_llm
    @pytest.mark.llm
    def test_trigger_latency_under_12s(self):
        """Full Nemotron roundtrip should complete in under 12 seconds."""
        body = self._trigger(55.0, 4)
        assert body["pipeline_latency_ms"] < 12_000, (
            f"pipeline latency {body['pipeline_latency_ms']:.0f}ms > 12s"
        )


# ═════════════════════════════════════════════════════════════════════════════
# 4b. guardrails unit tests  (no server, no LLM)
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.local
class TestGuardrailsUnit:
    """Direct import tests of fallback/guardrails.py — instant, zero cost."""

    def _check(self, output: dict, p99: float):
        from fallback.guardrails import _deterministic_check
        return _deterministic_check(output, p99)

    def _good(self, **overrides) -> dict:
        base = {"action": "conservative_follow", "steering": 0.1,
                "throttle": 0.2, "brake": 0.0, "confidence": 0.9}
        return {**base, **overrides}

    def test_valid_conservative_follow(self):
        ok, reason = self._check(self._good(), 60.0)
        assert ok, reason

    def test_valid_emergency_stop(self):
        ok, reason = self._check(
            {"action": "emergency_stop", "steering": 0.0, "throttle": 0.0, "brake": 1.0, "confidence": 1.0},
            160.0,
        )
        assert ok, reason

    def test_valid_pull_over(self):
        ok, reason = self._check(
            {"action": "pull_over", "steering": 0.2, "throttle": 0.15, "brake": 0.3, "confidence": 0.8},
            85.0,
        )
        assert ok, reason

    def test_blocks_unknown_action(self):
        ok, _ = self._check(self._good(action="warp_speed"), 50.0)
        assert not ok

    def test_blocks_throttle_over_ceiling(self):
        ok, reason = self._check(self._good(throttle=0.8), 50.0)
        assert not ok
        assert "throttle" in reason

    def test_blocks_throttle_exactly_at_ceiling_plus_epsilon(self):
        ok, _ = self._check(self._good(throttle=0.501), 50.0)
        assert not ok

    def test_allows_throttle_exactly_at_ceiling(self):
        ok, _ = self._check(self._good(throttle=0.5), 50.0)
        assert ok

    def test_blocks_steering_above_1(self):
        ok, reason = self._check(self._good(steering=1.1), 50.0)
        assert not ok
        assert "steering" in reason

    def test_blocks_steering_below_minus_1(self):
        ok, reason = self._check(self._good(steering=-1.5), 50.0)
        assert not ok
        assert "steering" in reason

    def test_blocks_brake_over_1(self):
        ok, reason = self._check(self._good(brake=1.2), 50.0)
        # brake > 1 actually passes steering check but fails brake; depends on impl
        # check the overall result
        assert not ok

    def test_blocks_low_confidence(self):
        ok, reason = self._check(self._good(confidence=0.1), 50.0)
        assert not ok
        assert "confidence" in reason

    def test_blocks_conservative_at_p99_over_150(self):
        """p99>150ms must be emergency_stop — any other action blocked."""
        ok, reason = self._check(self._good(action="conservative_follow"), 155.0)
        assert not ok
        assert "emergency_stop" in reason

    def test_allows_emergency_stop_at_p99_over_150(self):
        ok, _ = self._check(
            {"action": "emergency_stop", "steering": 0.0, "throttle": 0.0, "brake": 1.0, "confidence": 1.0},
            155.0,
        )
        assert ok

    def test_blocks_emergency_stop_with_nonzero_throttle(self):
        ok, reason = self._check(
            {"action": "emergency_stop", "steering": 0.0, "throttle": 0.05, "brake": 1.0, "confidence": 1.0},
            50.0,
        )
        assert not ok
        assert "throttle" in reason

    def test_blocks_missing_required_fields(self):
        ok, reason = self._check({"action": "conservative_follow", "throttle": 0.2}, 50.0)
        assert not ok
        assert "missing" in reason

    def test_validate_blocks_returns_safe_default(self):
        from fallback.guardrails import validate, SAFE_DEFAULT
        bad = {"action": "warp_speed", "steering": 5.0, "throttle": 1.0, "brake": 0.0, "confidence": 0.99}
        final, passed, reason = asyncio.run(validate(bad, 50.0))
        assert not passed
        assert final["action"] == SAFE_DEFAULT["action"]
        assert final["guardrails_blocked"] is True

    def test_validate_passes_good_output(self):
        from fallback.guardrails import validate
        good = {"action": "conservative_follow", "steering": 0.05, "throttle": 0.2,
                "brake": 0.0, "confidence": 0.85, "reason": "test"}
        final, passed, reason = asyncio.run(validate(good, 55.0))
        assert passed
        assert reason == "ok"
        assert final is good


# ═════════════════════════════════════════════════════════════════════════════
# 5. control  (local :8002)
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.local
class TestControl:

    def _control(self, action: str, steering: float, throttle: float, brake: float,
                 confidence: float = 0.9, reason: str = "test") -> dict:
        r = _post(CONTROL_SVC_URL, "/control", {
            "action": action, "steering": steering,
            "throttle": throttle, "brake": brake,
            "confidence": confidence, "reason": reason,
        })
        assert r.status_code == 200
        return r.json()

    def _command(self, steering: float, throttle: float, brake: float) -> dict:
        r = _post(CONTROL_SVC_URL, "/command",
                  {"steering": steering, "throttle": throttle, "brake": brake})
        assert r.status_code == 200
        return r.json()

    def test_health_status_ok(self):
        assert _get(CONTROL_SVC_URL, "/health").json()["status"] == "ok"

    def test_health_vehicle_state_fields(self):
        v = _get(CONTROL_SVC_URL, "/health").json()["vehicle"]
        for f in ("speed_ms", "speed_kmh", "heading_deg", "x_m", "y_m",
                  "throttle", "brake", "steering", "active_source"):
            assert f in v, f"missing vehicle field: {f}"

    def test_health_active_source_valid(self):
        src = _get(CONTROL_SVC_URL, "/health").json()["active_source"]
        assert src in ("primary", "fallback")

    def test_health_fallback_locked_is_bool(self):
        assert isinstance(_get(CONTROL_SVC_URL, "/health").json()["fallback_locked"], bool)

    def test_metrics_prometheus_format(self):
        r = _get(CONTROL_SVC_URL, "/metrics")
        assert r.status_code == 200
        assert "# HELP" in r.text

    def test_metrics_required_names(self):
        text = _get(CONTROL_SVC_URL, "/metrics").text
        for name in (
            "control_commands_total",
            "control_vehicle_speed_ms",
            "control_vehicle_throttle",
            "control_vehicle_brake",
            "control_vehicle_steering",
            "control_fallback_active",
            "control_arbiter_switch_total",
            "control_emergency_stop_total",
        ):
            assert name in text, f"missing metric: {name}"

    def test_fallback_command_accepted(self):
        body = self._control("conservative_follow", 0.05, 0.25, 0.0)
        assert body["accepted"] is True
        assert body["source"] == "fallback"
        assert body["action"] == "conservative_follow"
        for f in ("applied", "vehicle", "fallback_hold_until"):
            assert f in body, f"missing response field: {f}"

    def test_emergency_stop_bypasses_ema(self):
        """brake must snap to 1.0 immediately — no EMA smoothing."""
        body = self._control("emergency_stop", 0.0, 0.0, 1.0)
        assert body["accepted"] is True
        assert body["applied"]["brake"]    == 1.0, "brake must be 1.0 immediately"
        assert body["applied"]["throttle"] == 0.0, "throttle must be 0.0 immediately"

    def test_fallback_sets_hold(self):
        body = self._control("emergency_stop", 0.0, 0.0, 1.0)
        assert body["fallback_hold_until"] > time.time(), "hold timestamp should be in the future"

    def test_primary_blocked_during_hold(self):
        self._control("emergency_stop", 0.0, 0.0, 1.0)
        body = self._command(0.0, 0.4, 0.0)
        assert body["accepted"] is False
        assert "fallback_hold_active" in body["reason"]

    def test_primary_accepted_after_hold_expires(self):
        """Wait for hold window to expire, then primary should be accepted.
        Set FALLBACK_HOLD_SECS=1 in env to make this fast."""
        hold_secs = float(os.getenv("FALLBACK_HOLD_SECS", "5"))
        self._control("emergency_stop", 0.0, 0.0, 1.0)

        # Poll until hold clears; watchdog may keep resetting if Modal p99 > SLO
        deadline = time.time() + hold_secs + 5.0
        while time.time() < deadline:
            if not _get(CONTROL_SVC_URL, "/health").json()["fallback_locked"]:
                break
            time.sleep(0.25)
        else:
            pytest.skip("hold never expired — watchdog continuously resetting (Modal p99 > SLO)")

        body = self._command(0.0, 0.2, 0.0)
        assert body["accepted"] is True, f"primary still blocked: {body}"

    def test_speed_increases_with_sustained_throttle(self):
        """Apply throttle for ~1.5s; simulated speed should increase."""
        hold_secs = float(os.getenv("FALLBACK_HOLD_SECS", "5"))
        self._control("emergency_stop", 0.0, 0.0, 1.0)
        time.sleep(1.0)
        v_stop = _get(CONTROL_SVC_URL, "/health").json()["vehicle"]["speed_ms"]

        # Poll until hold clears
        deadline = time.time() + hold_secs + 5.0
        while time.time() < deadline:
            if not _get(CONTROL_SVC_URL, "/health").json()["fallback_locked"]:
                break
            time.sleep(0.25)
        else:
            pytest.skip("hold never expired — watchdog continuously resetting (Modal p99 > SLO)")

        # Drive at 20 Hz for 2s to let EMA wash out brake from emergency_stop
        t_end = time.time() + 2.0
        while time.time() < t_end:
            self._command(0.0, 0.6, 0.0)
            time.sleep(0.05)
        v_after = _get(CONTROL_SVC_URL, "/health").json()["vehicle"]["speed_ms"]
        assert v_after > v_stop, f"speed did not increase: {v_stop:.2f} → {v_after:.2f} m/s"

    def test_ws_telemetry_schema(self):
        import websockets

        host = CONTROL_SVC_URL.replace("http://", "").split(":")[0]
        port = CONTROL_SVC_URL.rsplit(":", 1)[-1]
        url = f"ws://{host}:{port}/ws/telemetry"

        async def _run():
            frames: list[dict] = []
            async with websockets.connect(url, open_timeout=10) as ws:
                async def _read():
                    async for raw in ws:
                        frames.append(json.loads(raw))
                        if len(frames) >= 3:
                            break
                await asyncio.wait_for(_read(), timeout=15.0)
            return frames

        frames = asyncio.run(_run())
        assert len(frames) >= 3
        for frame in frames:
            for f in ("ts", "speed_ms", "speed_kmh", "heading_deg", "x_m", "y_m",
                      "throttle", "brake", "steering", "active_source", "fallback_locked",
                      "last_action", "last_cmd_source"):
                assert f in frame, f"missing telemetry field: {f}"

    def test_ws_telemetry_rate_approx_10hz(self):
        import websockets

        host = CONTROL_SVC_URL.replace("http://", "").split(":")[0]
        port = CONTROL_SVC_URL.rsplit(":", 1)[-1]
        url = f"ws://{host}:{port}/ws/telemetry"

        async def _run():
            frames: list[dict] = []
            t0 = time.perf_counter()
            async with websockets.connect(url, open_timeout=10) as ws:
                async def _read():
                    async for raw in ws:
                        frames.append(json.loads(raw))
                        if len(frames) >= 20:
                            break
                await asyncio.wait_for(_read(), timeout=15.0)
            return frames, time.perf_counter() - t0

        frames, elapsed = asyncio.run(_run())
        fps = len(frames) / elapsed
        assert 6 <= fps <= 14, f"telemetry rate {fps:.1f} Hz outside expected [6, 14] Hz band"

    def test_ws_telemetry_timestamps_monotone(self):
        import websockets

        host = CONTROL_SVC_URL.replace("http://", "").split(":")[0]
        port = CONTROL_SVC_URL.rsplit(":", 1)[-1]
        url = f"ws://{host}:{port}/ws/telemetry"

        async def _run():
            frames: list[dict] = []
            async with websockets.connect(url, open_timeout=10) as ws:
                async def _read():
                    async for raw in ws:
                        frames.append(json.loads(raw))
                        if len(frames) >= 5:
                            break
                await asyncio.wait_for(_read(), timeout=15.0)
            return frames

        frames = asyncio.run(_run())
        timestamps = [f["ts"] for f in frames]
        assert timestamps == sorted(timestamps), f"telemetry ts not monotone: {timestamps}"


# ═════════════════════════════════════════════════════════════════════════════
# 6. End-to-end  (all services)
# ═════════════════════════════════════════════════════════════════════════════

class TestEndToEnd:

    def test_all_local_services_healthy(self):
        failed = []
        for name, url in (
            ("watchdog", WATCHDOG_URL),
            ("fallback", FALLBACK_SVC_URL),
            ("control",  CONTROL_SVC_URL),
        ):
            try:
                r = _get(url, "/health", timeout=5.0)
                if r.status_code != 200 or r.json().get("status") != "ok":
                    failed.append(f"{name} (status {r.status_code})")
            except Exception as exc:
                failed.append(f"{name} ({exc})")
        assert not failed, f"services not healthy: {failed}"

    def test_all_local_metrics_reachable(self):
        failed = []
        for name, url in (
            ("watchdog", WATCHDOG_URL),
            ("fallback", FALLBACK_SVC_URL),
            ("control",  CONTROL_SVC_URL),
        ):
            try:
                r = _get(url, "/metrics", timeout=5.0)
                if r.status_code != 200 or "# HELP" not in r.text:
                    failed.append(name)
            except Exception as exc:
                failed.append(f"{name} ({exc})")
        assert not failed, f"metrics not reachable: {failed}"

    @needs_llm
    @pytest.mark.llm
    def test_breach_flows_watchdog_to_control(self):
        """
        Directly trigger fallback (simulating watchdog breach) and verify
        control server reflects the fallback action.
        """
        r = _post(FALLBACK_SVC_URL, "/trigger", {
            "reason": "e2e_integration_test",
            "p99_ms": 65.0,
            "consecutive_breaches": 3,
            "ts": time.time(),
        }, timeout=LLM_TIMEOUT)
        assert r.status_code == 200
        body = r.json()
        assert body["received"] is True
        assert body["forwarded_to_control"] is True, (
            "fallback did not forward to control — is control/server.py running on :8002?"
        )

        health = _get(CONTROL_SVC_URL, "/health").json()
        assert health["active_source"] == "fallback", (
            f"control active_source={health['active_source']!r} after breach, expected 'fallback'"
        )
        assert health["fallback_locked"] is True

    @needs_perception
    def test_watchdog_p99_is_populated(self):
        """Watchdog has a valid p99 reading from perception WS frames."""
        w = _get(WATCHDOG_URL, "/health").json()["p99_ms"]
        if w is None:
            pytest.skip("p99 not yet populated — run after 10+ frames processed")
        assert isinstance(w, float) and w > 0, f"unexpected watchdog p99: {w}"

    @needs_perception
    @needs_llm
    @pytest.mark.llm
    @pytest.mark.modal
    def test_full_pipeline_all_services_healthy_simultaneously(self):
        """Snapshot health of all 5 services at once — none should report error."""
        services = {
            "carla":      (CARLA_URL,       "/health"),
            "perception": (PERCEPTION_URL,  "/health"),
            "watchdog":   (WATCHDOG_URL,    "/health"),
            "fallback":   (FALLBACK_SVC_URL, "/health"),
            "control":    (CONTROL_SVC_URL,  "/health"),
        }
        results = {}
        for name, (url, path) in services.items():
            try:
                body = _get(url, path, timeout=8.0).json()
                results[name] = body.get("status", "missing-status-field")
            except Exception as exc:
                results[name] = f"ERROR: {exc}"

        not_ok = {k: v for k, v in results.items() if v not in ("ok", "initializing")}
        assert not not_ok, f"services not healthy: {not_ok}"


# ═════════════════════════════════════════════════════════════════════════════
# 7. chaos proxy  (local :9100)
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.local
class TestChaosProxy:
    """
    Tests for chaos/proxy.py on port 9100.
    Proxy must be running with UPSTREAM_WS_URL pointed at perception.
    """

    def _inject(self, fault_type: str, intensity: float, duration_s: float = 30.0) -> dict:
        r = _post(CHAOS_URL, "/inject",
                  {"fault_type": fault_type, "intensity": intensity, "duration_s": duration_s})
        assert r.status_code == 201, f"inject returned {r.status_code}: {r.text}"
        return r.json()

    def _clear(self) -> dict:
        import httpx
        r = httpx.delete(f"{CHAOS_URL}/inject", timeout=HTTP_TIMEOUT)
        assert r.status_code == 200
        return r.json()

    def test_health_ok(self):
        assert _get(CHAOS_URL, "/health").json()["status"] == "ok"

    def test_health_fields_present(self):
        body = _get(CHAOS_URL, "/health").json()
        for f in ("upstream_connected", "upstream_url", "active_fault", "subscribers"):
            assert f in body, f"missing health field: {f}"

    def test_status_fields_present(self):
        body = _get(CHAOS_URL, "/status").json()
        for f in ("upstream_connected", "subscribers", "fault", "stats"):
            assert f in body, f"missing status field: {f}"

    def test_metrics_prometheus_format(self):
        r = _get(CHAOS_URL, "/metrics")
        assert r.status_code == 200
        assert "# HELP" in r.text

    def test_metrics_required_names(self):
        text = _get(CHAOS_URL, "/metrics").text
        for name in (
            "chaos_frames_upstream_total",
            "chaos_frames_forwarded_total",
            "chaos_frames_dropped_total",
            "chaos_frames_corrupted_total",
            "chaos_fault_active",
            "chaos_subscribers",
            "chaos_upstream_connected",
        ):
            assert name in text, f"missing metric: {name}"

    def test_inject_p99_inflation_accepted(self):
        body = self._inject("p99_inflation", 40.0, 5.0)
        assert body["injected"] is True
        assert body["fault_type"] == "p99_inflation"
        assert body["intensity"] == 40.0
        assert body["active"] is True
        self._clear()

    def test_inject_blackout_accepted(self):
        body = self._inject("blackout", 1.0, 5.0)
        assert body["injected"] is True
        assert body["fault_type"] == "blackout"
        self._clear()

    def test_inject_frame_drop_accepted(self):
        body = self._inject("frame_drop", 0.5, 5.0)
        assert body["injected"] is True
        self._clear()

    def test_inject_latency_spike_accepted(self):
        body = self._inject("latency_spike", 20.0, 5.0)
        assert body["injected"] is True
        self._clear()

    def test_inject_corrupt_frame_accepted(self):
        body = self._inject("corrupt_frame", 0.3, 5.0)
        assert body["injected"] is True
        self._clear()

    def test_clear_deactivates_fault(self):
        self._inject("blackout", 1.0, 60.0)
        body = self._clear()
        assert body["cleared"] is True
        assert body["was_active"] is True
        assert _get(CHAOS_URL, "/health").json()["active_fault"] is None

    def test_clear_when_no_fault_graceful(self):
        self._clear()  # ensure no fault first
        body = self._clear()
        assert body["cleared"] is True
        assert body["was_active"] is False

    def test_status_shows_active_fault(self):
        self._inject("frame_drop", 0.8, 60.0)
        fault = _get(CHAOS_URL, "/status").json()["fault"]
        assert fault is not None
        assert fault["fault_type"] == "frame_drop"
        assert fault["active"] is True
        self._clear()

    def test_inject_replaces_previous_fault(self):
        self._inject("blackout", 1.0, 60.0)
        self._inject("frame_drop", 0.5, 60.0)
        fault = _get(CHAOS_URL, "/status").json()["fault"]
        assert fault["fault_type"] == "frame_drop", "second inject should replace first"
        self._clear()

    def test_invalid_fault_type_rejected(self):
        import httpx
        r = httpx.post(f"{CHAOS_URL}/inject",
                       json={"fault_type": "not_a_real_fault", "intensity": 1.0, "duration_s": 5.0},
                       timeout=HTTP_TIMEOUT)
        assert r.status_code == 422, f"expected 422 for invalid fault_type, got {r.status_code}"

    def test_duration_above_max_rejected(self):
        import httpx
        r = httpx.post(f"{CHAOS_URL}/inject",
                       json={"fault_type": "blackout", "intensity": 1.0, "duration_s": 9999.0},
                       timeout=HTTP_TIMEOUT)
        assert r.status_code == 422, f"expected 422 for duration>300, got {r.status_code}"

    @needs_perception
    def test_upstream_connected_when_perception_deployed(self):
        assert _get(CHAOS_URL, "/health").json()["upstream_connected"] is True

    @pytest.mark.asyncio
    @needs_perception
    async def test_ws_proxies_detection_messages(self):
        """WS /ws/detections should pass through perception messages unmodified."""
        self._clear()  # no fault
        host = CHAOS_URL.replace("http://", "").split(":")[0]
        port = CHAOS_URL.rsplit(":", 1)[-1]
        url = f"ws://{host}:{port}/ws/detections"

        import websockets
        frames: list[dict] = []
        async with websockets.connect(url, open_timeout=WS_TIMEOUT) as ws:
            async def _read():
                async for raw in ws:
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    if msg.get("type") in ("status", "error"):
                        continue
                    frames.append(msg)
                    if len(frames) >= 3:
                        break
            await asyncio.wait_for(_read(), timeout=WS_TIMEOUT)

        assert len(frames) >= 3
        for frame in frames:
            assert "p99_ms" in frame
            assert "slo_ok" in frame

    @pytest.mark.asyncio
    @needs_perception
    async def test_p99_inflation_rewrites_slo_ok(self):
        """With p99_inflation active, downstream must see slo_ok=False."""
        self._inject("p99_inflation", 40.0, 30.0)
        host = CHAOS_URL.replace("http://", "").split(":")[0]
        port = CHAOS_URL.rsplit(":", 1)[-1]
        url = f"ws://{host}:{port}/ws/detections"

        try:
            import websockets
            frames: list[dict] = []
            async with websockets.connect(url, open_timeout=WS_TIMEOUT) as ws:
                async def _read():
                    async for raw in ws:
                        try:
                            msg = json.loads(raw)
                        except Exception:
                            continue
                        if msg.get("type") in ("status", "error"):
                            continue
                        frames.append(msg)
                        if len(frames) >= 5:
                            break
                await asyncio.wait_for(_read(), timeout=WS_TIMEOUT)

            assert all(not f["slo_ok"] for f in frames), (
                "p99_inflation fault should set slo_ok=False on all frames"
            )
            assert all(f["p99_ms"] >= 40.0 for f in frames)
        finally:
            self._clear()


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--tb=short", *sys.argv[1:]]))
