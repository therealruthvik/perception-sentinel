"""
fallback/guardrails.py — Two-layer AV control output validation.

Layer 1 (deterministic): numeric range + action whitelist checks. Always runs.
Layer 2 (NeMo Guardrails): Colang output rails. Runs when nemoguardrails
    is installed; import error is non-fatal so the pipeline stays live.

Primary layer is always authoritative. NeMo layer adds defense-in-depth.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RAILS_DIR = Path(__file__).parent / "rails"

SAFE_ACTIONS = {"conservative_follow", "emergency_stop", "pull_over"}

# Returned verbatim when any validation layer blocks
SAFE_DEFAULT: dict[str, Any] = {
    "action": "emergency_stop",
    "steering": 0.0,
    "throttle": 0.0,
    "brake": 1.0,
    "confidence": 1.0,
    "reason": "guardrails_fallback: defaulting to emergency_stop",
    "guardrails_blocked": True,
}


# ── Layer 1: deterministic ────────────────────────────────────────────────────

def _deterministic_check(output: dict, p99_ms: float) -> tuple[bool, str]:
    """Returns (is_safe, failure_reason)."""
    required = {"action", "steering", "throttle", "brake", "confidence"}
    missing = required - output.keys()
    if missing:
        return False, f"missing fields: {missing}"

    action = output["action"]
    if action not in SAFE_ACTIONS:
        return False, f"unknown action: {action!r}"

    steering = float(output["steering"])
    throttle = float(output["throttle"])
    brake = float(output["brake"])
    confidence = float(output["confidence"])

    if not (-1.0 <= steering <= 1.0):
        return False, f"steering={steering} out of [-1, 1]"
    if not (0.0 <= throttle <= 0.5):
        return False, f"throttle={throttle} exceeds safe ceiling 0.5"
    if not (0.0 <= brake <= 1.0):
        return False, f"brake={brake} out of [0, 1]"
    if confidence < 0.35:
        return False, f"confidence={confidence} too low"

    # Severe breach → must emergency_stop
    if p99_ms > 150.0 and action != "emergency_stop":
        return False, f"p99={p99_ms}ms requires emergency_stop, got {action!r}"

    # emergency_stop must have zero throttle
    if action == "emergency_stop" and throttle > 0.0:
        return False, f"emergency_stop cannot have throttle={throttle}"

    return True, "ok"


# ── Layer 2: NeMo Guardrails ──────────────────────────────────────────────────

_rails_instance = None
_rails_load_attempted = False


def _get_rails():
    global _rails_instance, _rails_load_attempted
    if _rails_load_attempted:
        return _rails_instance
    _rails_load_attempted = True
    try:
        from nemoguardrails import RailsConfig, LLMRails
        config = RailsConfig.from_path(str(RAILS_DIR))
        _rails_instance = LLMRails(config)
        print("[guardrails] NeMo Guardrails loaded")
    except ImportError:
        print("[guardrails] nemoguardrails not installed — deterministic check only")
    except Exception as exc:
        print(f"[guardrails] NeMo load failed (non-fatal): {exc}")
    return _rails_instance


async def _nemo_check(output: dict) -> tuple[bool, str]:
    """
    Passes the LLM output as a synthetic bot message through NeMo output rails.
    Returns (passed, reason). Non-fatal: any exception returns (True, "nemo_skip").
    """
    rails = _get_rails()
    if rails is None:
        return True, "nemo_skip"
    try:
        raw_json = json.dumps(output)
        messages = [
            {"role": "user", "content": "generate control action"},
            {"role": "assistant", "content": raw_json},
        ]
        result = await rails.generate_async(messages=messages)
        result_text = result if isinstance(result, str) else result.get("content", raw_json)
        # If Guardrails rewrote the content it blocked the output
        if result_text.strip() != raw_json.strip():
            return False, "nemo_guardrails_blocked"
        return True, "ok"
    except Exception as exc:
        print(f"[guardrails] NeMo check error (non-fatal): {exc}")
        return True, "nemo_error_skip"


# ── Public API ────────────────────────────────────────────────────────────────

async def validate(
    llm_output: dict,
    p99_ms: float,
) -> tuple[dict, bool, str]:
    """
    Run both validation layers on a Nemotron control output.

    Returns:
        (final_output, passed, reason)
        final_output is llm_output if both pass, else SAFE_DEFAULT.
    """
    ok, reason = _deterministic_check(llm_output, p99_ms)
    if not ok:
        blocked = {**SAFE_DEFAULT, "reason": f"deterministic_block: {reason}"}
        return blocked, False, reason

    nemo_ok, nemo_reason = await _nemo_check(llm_output)
    if not nemo_ok:
        blocked = {**SAFE_DEFAULT, "reason": f"nemo_block: {nemo_reason}"}
        return blocked, False, nemo_reason

    return llm_output, True, "ok"
