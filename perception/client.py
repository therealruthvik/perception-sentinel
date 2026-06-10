"""
perception/client.py — Connect to perception pipeline and stream detection results.

Usage:
    python perception/client.py wss://<modal-url>/ws/detections

Deps (local only):
    pip install websockets
"""
import argparse
import asyncio
import json
import sys


async def run(url: str) -> None:
    try:
        import websockets
    except ImportError:
        sys.exit("missing dep: pip install websockets")

    print(f"[client] connecting → {url}")
    async with websockets.connect(url, max_size=1024 * 1024, open_timeout=120) as ws:
        print("[client] connected (ctrl-c to stop)")
        async for raw in ws:
            msg = json.loads(raw)

            if msg.get("type") == "status":
                print(f"  [server] {msg['msg']}")
                continue

            if msg.get("type") == "error":
                print(f"  [server] ERROR: {msg['msg']}")
                break

            frame = msg["frame"]
            lat = msg["latency_ms"]
            p99 = msg["p99_ms"]
            slo = "ok" if msg["slo_ok"] else "BREACH"
            dets = msg["detections"]
            det_str = ", ".join(
                f"{d['class']}@{d['conf']:.2f}" for d in dets
            ) or "—"
            print(
                f"  [{frame:06d}]  lat={lat:5.1f}ms  p99={p99:5.1f}ms  "
                f"slo={slo:<6}  dets=[{det_str}]"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="perception-sentinel detection stream client"
    )
    parser.add_argument(
        "url",
        help="wss://<modal-url>/ws/detections",
    )
    args = parser.parse_args()
    try:
        asyncio.run(run(args.url))
    except KeyboardInterrupt:
        print("\n[client] stopped")


if __name__ == "__main__":
    main()
