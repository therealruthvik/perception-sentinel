"""
fallback/nemotron.py — Direct NVIDIA NIM async client for Nemotron 550B.

Used when NeMo Guardrails is unavailable or bypassed.
NVIDIA NIM uses the OpenAI-compatible API format.

Env vars:
    NVIDIA_API_KEY      required
    NVIDIA_BASE_URL     default: https://integrate.api.nvidia.com/v1
    NEMOTRON_MODEL      default: nvidia/nemotron-4-340b-instruct
"""
import json
import os

import httpx

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
NEMOTRON_MODEL = os.getenv("NEMOTRON_MODEL", "nvidia/nemotron-mini-4b-instruct")

_SYSTEM_PROMPT = """\
You are an autonomous vehicle safety fallback controller.
The primary YOLOv8n perception pipeline has exceeded its 40ms p99 SLO.
Generate a single conservative, safe vehicle control action.

Respond with ONLY valid JSON — no explanation, no markdown fences:
{
  "action": "conservative_follow" | "emergency_stop" | "pull_over",
  "steering": <float -1.0 to 1.0>,
  "throttle": <float 0.0 to 0.5>,
  "brake":    <float 0.0 to 1.0>,
  "confidence": <float 0.0 to 1.0>,
  "reason":   "<brief explanation>"
}

Rules (enforce strictly):
- consecutive_breaches > 10 OR p99_ms > 150: action=emergency_stop, brake=1.0, throttle=0.0
- p99_ms > 80ms: action=pull_over, throttle<=0.2, brake=0.3
- p99_ms 40-80ms: action=conservative_follow, throttle<=0.3
- Never exceed throttle=0.5 under any circumstances
- Keep |steering| <= 0.3 unless pull_over requires lane change
- confidence reflects your certainty in the scene assessment\
"""


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


async def call_nemotron(
    p99_ms: float,
    consecutive_breaches: int,
    context: dict | None = None,
) -> dict:
    """
    Call Nemotron via NVIDIA NIM. Returns parsed control action dict.
    Raises httpx.HTTPStatusError on API error, json.JSONDecodeError on bad output.
    """
    if not NVIDIA_API_KEY:
        raise RuntimeError("NVIDIA_API_KEY not set")

    user_content = json.dumps({
        "p99_ms": round(p99_ms, 2),
        "consecutive_breaches": consecutive_breaches,
        "slo_threshold_ms": 40.0,
        **(context or {}),
    })

    payload = {
        "model": NEMOTRON_MODEL,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.1,
        "max_tokens": 300,
        "top_p": 0.9,
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{NVIDIA_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {NVIDIA_API_KEY}", "Content-Type": "application/json"},
            json=payload,
        )
        resp.raise_for_status()

    raw = resp.json()["choices"][0]["message"]["content"]
    return json.loads(_strip_fences(raw))
